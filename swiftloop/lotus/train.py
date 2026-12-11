import argparse
import json
import os
import time

import torch

from .codi import CODILotus, save_lora
from .model import ANSWER_PROMPT

PRESETS = {
    "1b": {"model": "meta-llama/Llama-3.2-1B-Instruct", "lr": 8e-4, "epochs": 10, "bs": 16},
    "3b": {"model": "meta-llama/Llama-3.2-3B-Instruct", "lr": 3e-4, "epochs": 8, "bs": 8},
}
TRAIN_DATA = "zen-E/GSM8k-Aug"


def find_boundary(seq, prompt_ids):
    n = len(prompt_ids)
    for i in range(len(seq) - n, -1, -1):
        if seq[i:i + n] == prompt_ids:
            return i + n
    raise ValueError("answer prompt not found")


def distill_index(seq, prompt_ids, tok):
    p = find_boundary(seq, prompt_ids)
    return p if tok.decode([seq[p]]).strip() == "" else p - 1


def build_examples(split, tok, K, c, max_token_num=200, limit=0):
    from datasets import load_dataset
    raw = load_dataset(TRAIN_DATA)[split]
    prompt_ids = tok(ANSWER_PROMPT, add_special_tokens=False)["input_ids"]
    out, skipped = [], 0
    for ex in raw:
        if limit and len(out) >= limit:
            break
        if len(tok.encode(ex["question"] + ex["cot"] + ex["answer"])) > max_token_num:
            skipped += 1
            continue
        ans = ex["answer"].split(" ")[-1]
        if not ans[0].isdigit():
            skipped += 1
            continue
        steps = ex["cot"].split(" ")
        q = tok(ex["question"])["input_ids"]
        a = tok(f"{ANSWER_PROMPT} {ans}".replace("####", ""), add_special_tokens=False)["input_ids"]
        a = a + [tok.eos_token_id]
        cot = tok(" ".join(steps[:-1]), add_special_tokens=False)["input_ids"] if len(steps) > 1 else []
        ref = q + cot + a
        out.append({"q": q, "a": a, "ref": ref, "ref_q": len(q), "ref_pos": distill_index(ref, prompt_ids, tok),
                    "sfx_pos": 1 + distill_index(a, prompt_ids, tok),
                    "steps": [tok(s, add_special_tokens=False)["input_ids"][:c] for s in steps[:K]], "answer": ans})
    return out, skipped


class Collate:
    def __init__(self, pad_id, end_id, n_loop, c):
        self.pad_id, self.end_id, self.n_loop, self.c = pad_id, end_id, n_loop, c

    def __call__(self, batch):
        B = len(batch)
        Lq = max(len(e["q"]) for e in batch)
        q_ids = torch.full((B, Lq), self.pad_id, dtype=torch.long)
        q_mask = torch.zeros(B, Lq, dtype=torch.long)
        Ls = max(len(e["a"]) for e in batch) + 1
        sfx_ids = torch.full((B, Ls), self.pad_id, dtype=torch.long)
        sfx_mask = torch.zeros(B, Ls, dtype=torch.long)
        sfx_labels = torch.full((B, Ls), -100, dtype=torch.long)
        Lr = max(len(e["ref"]) for e in batch)
        ref_ids = torch.full((B, Lr), self.pad_id, dtype=torch.long)
        ref_mask = torch.zeros(B, Lr, dtype=torch.long)
        ref_labels = torch.full((B, Lr), -100, dtype=torch.long)
        read_tgt = torch.full((B, self.n_loop), -100, dtype=torch.long)
        for i, e in enumerate(batch):
            q_ids[i, Lq - len(e["q"]):] = torch.tensor(e["q"])
            q_mask[i, Lq - len(e["q"]):] = 1
            s = [self.end_id] + e["a"]
            sfx_ids[i, :len(s)] = torch.tensor(s)
            sfx_mask[i, :len(s)] = 1
            sfx_labels[i, 1:len(s)] = torch.tensor(e["a"])
            ref_ids[i, :len(e["ref"])] = torch.tensor(e["ref"])
            ref_mask[i, :len(e["ref"])] = 1
            ref_labels[i, e["ref_q"]:len(e["ref"])] = torch.tensor(e["ref"][e["ref_q"]:])
            for b, st in enumerate(e["steps"]):
                read_tgt[i, b * self.c: b * self.c + len(st)] = torch.tensor(st)
        return {"q_ids": q_ids, "q_mask": q_mask, "sfx_ids": sfx_ids, "sfx_mask": sfx_mask, "sfx_labels": sfx_labels,
                "sfx_pos": torch.tensor([e["sfx_pos"] for e in batch]), "read_tgt": read_tgt, "ref_ids": ref_ids,
                "ref_mask": ref_mask, "ref_labels": ref_labels, "ref_pos": torch.tensor([e["ref_pos"] for e in batch])}


def train(args):
    from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    class LossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            out = model(**inputs)
            if self.state.global_step % self.args.logging_steps == 0 and self.model.training:
                self._parts = {k: float(v) for k, v in out.items() if k != "loss"}
            return out["loss"]

        def log(self, logs, *a, **k):
            if getattr(self, "_parts", None) and "loss" in logs:
                logs.update(self._parts)
            super().log(logs, *a, **k)

    class SaveLoraEachEpoch(TrainerCallback):
        def on_epoch_end(self, targs, state, control, model=None, **kw):
            control.should_save = True
            if state.is_world_process_zero:
                save_lora(model.module if hasattr(model, "module") else model,
                          os.path.join(args.out, f"lora_epoch{round(state.epoch)}.pt"))

    rank0 = int(os.environ.get("RANK", "0")) == 0
    tok = AutoTokenizer.from_pretrained(args.model)
    model = CODILotus(args.model, K=args.K, c=args.c, R=args.R, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                      read_w=args.read_w, distill_factor=args.distill_factor, teacher_w=args.teacher_w)
    train_set, skipped = build_examples("train", tok, args.K, args.c, max_token_num=args.max_token_num,
                                        limit=args.limit)
    if rank0:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"train examples {len(train_set)} (skipped {skipped}); "
              f"trainable params {n_trainable / 1e6:.1f}M", flush=True)
        with open(os.path.join(args.out, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=max(1, args.global_bs // (args.bs * world)),
        num_train_epochs=args.epochs, max_steps=args.max_steps if args.max_steps else -1,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03, weight_decay=0.1,
        max_grad_norm=args.max_grad_norm, bf16=True, logging_steps=10,
        save_strategy="steps" if not args.max_steps else "no", save_steps=args.save_steps, save_total_limit=1,
        save_safetensors=False, report_to="none", seed=args.seed, dataloader_num_workers=2,
        remove_unused_columns=False, ddp_find_unused_parameters=False, disable_tqdm=True,
        use_cpu=not torch.cuda.is_available())
    trainer = LossTrainer(model=model, args=targs, train_dataset=train_set,
                          data_collator=Collate(model.pad_id, model.end_id, model.n_loop, args.c),
                          callbacks=[SaveLoraEachEpoch()])
    t0 = time.time()
    resume = args.resume and any(d.startswith("checkpoint-") for d in os.listdir(args.out))
    trainer.train(resume_from_checkpoint=True if resume else None)
    if rank0:
        print(f"train done in {(time.time() - t0) / 3600:.2f} h", flush=True)
        save_lora(model, os.path.join(args.out, "lora_final.pt"))


def main():
    ap = argparse.ArgumentParser(prog="python -m swiftloop.lotus.train")
    ap.add_argument("--preset", default="1b", choices=list(PRESETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--bs", type=int, default=None)
    ap.add_argument("--global_bs", type=int, default=128)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--c", type=int, default=25)
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--lora_r", type=int, default=128)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--read_w", type=float, default=0.05)
    ap.add_argument("--distill_factor", type=float, default=20.0)
    ap.add_argument("--teacher_w", type=float, default=1.0)
    ap.add_argument("--max_token_num", type=int, default=200)
    ap.add_argument("--max_grad_norm", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    for k, v in PRESETS[args.preset].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    os.makedirs(args.out, exist_ok=True)
    train(args)


if __name__ == "__main__":
    main()
