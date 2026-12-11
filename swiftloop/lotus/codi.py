import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import clone_cache

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
NEW_TOKEN_SEED = 0


class CODILotus(nn.Module):
    accepts_loss_kwargs = False

    def __init__(self, base, K=6, c=25, R=6, lora_r=128, lora_alpha=32, read_w=0.05, distill_factor=20.0,
                 teacher_w=1.0):
        super().__init__()
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        V = model.config.vocab_size
        self.pad_id, self.start_id, self.end_id, self.lat_id = V, V + 1, V + 2, V + 3
        model.resize_token_embeddings(V + 4, mean_resizing=False)
        emb = model.get_input_embeddings().weight
        with torch.no_grad():
            old = emb[:V].float()
            g = torch.Generator().manual_seed(NEW_TOKEN_SEED)
            emb[V:] = (old.mean(0) + old.std(0) * torch.randn(4, old.size(1), generator=g)).to(emb.dtype)
        cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.1,
                         target_modules=LORA_TARGETS, init_lora_weights=True)
        self.lm = get_peft_model(model, cfg)
        self.K, self.c, self.R = K, c, R
        self.n_loop = 1 + K * c
        self.read_w, self.distill_factor, self.teacher_w = read_w, distill_factor, teacher_w

    @property
    def causal(self):
        return self.lm.base_model.model

    @property
    def backbone(self):
        return self.causal.model

    def passes(self, q_ids, q_mask):
        from transformers import DynamicCache
        llama = self.backbone
        B = q_ids.size(0)
        Lq = q_mask.sum(1)
        kv_q = llama(input_ids=q_ids, attention_mask=q_mask, position_ids=(q_mask.cumsum(1) - 1).clamp(min=0),
                     past_key_values=DynamicCache(), use_cache=True).past_key_values
        ids = torch.full((B, self.n_loop), self.lat_id, dtype=torch.long, device=q_ids.device)
        ids[:, 0] = self.start_id
        X0 = self.causal.get_input_embeddings()(ids)
        pos = Lq[:, None] + torch.arange(self.n_loop, device=q_ids.device)[None]
        mask = torch.cat([q_mask, torch.ones_like(ids)], 1)
        h = None
        for _ in range(self.R + 1):
            X = X0 if h is None else torch.cat([X0[:, :1], X0[:, 1:] + h[:, 1:]], 1)
            o = llama(inputs_embeds=X, attention_mask=mask, position_ids=pos, past_key_values=clone_cache(kv_q),
                      use_cache=True)
            h = o.last_hidden_state
        return h, o.past_key_values, mask, Lq

    def forward(self, q_ids, q_mask, sfx_ids, sfx_mask, sfx_labels, sfx_pos, read_tgt, ref_ids, ref_mask, ref_labels,
                ref_pos, **kw):
        llama, head = self.backbone, self.causal.lm_head
        rows = torch.arange(q_ids.size(0), device=q_ids.device)
        h, kv, mask, Lq = self.passes(q_ids, q_mask)
        Ls = sfx_ids.size(1)
        o = llama(input_ids=sfx_ids, attention_mask=torch.cat([mask, sfx_mask], 1),
                  position_ids=Lq[:, None] + self.n_loop + torch.arange(Ls, device=q_ids.device)[None],
                  past_key_values=kv, use_cache=False, output_hidden_states=True)
        logits = head(o.last_hidden_state)
        ce_s = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), sfx_labels[:, 1:].flatten(), ignore_index=-100)
        sel = read_tgt != -100
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.read_w > 0):
            ce_r = F.cross_entropy(head(h[sel]).float(), read_tgt[sel]) if sel.any() else logits.sum() * 0
        read = self.read_w * ce_r if self.read_w > 0 else 0
        ot = llama(input_ids=ref_ids, attention_mask=ref_mask, use_cache=False, output_hidden_states=True)
        lt = head(ot.last_hidden_state)
        ce_t = F.cross_entropy(lt[:, :-1].flatten(0, 1).float(), ref_labels[:, 1:].flatten(), ignore_index=-100)
        dist = 0
        for hs, ht in zip(o.hidden_states, ot.hidden_states):
            s, t = hs[rows, sfx_pos].float(), ht[rows, ref_pos].detach().float()
            dist = dist + F.smooth_l1_loss(s, t) / t.std()
        dist = dist / len(o.hidden_states)
        loss = ce_s + self.distill_factor * dist + self.teacher_w * ce_t + read
        return {"loss": loss, "ce_s": ce_s.detach(), "distill": dist.detach(), "ce_t": ce_t.detach(),
                "ce_r": ce_r.detach()}


def load_codi(base, ckpt, device="cuda", **kw):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base)
    model = CODILotus(base, **kw)
    sd = torch.load(ckpt, map_location="cpu")
    new_emb = sd.pop("new_tok_emb", None)
    if new_emb is not None:
        assert torch.equal(new_emb, model.causal.get_input_embeddings().weight[model.pad_id:].detach()), \
            "new-token embeddings differ from the checkpoint"
    missing, _ = model.load_state_dict(sd, strict=False)
    assert any("lora" in k for k in sd) and not [k for k in missing if "lora" in k], "LoRA weights missing"
    return model.to(device).eval(), tok


def save_lora(model, path):
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora" in k}
    sd["new_tok_emb"] = model.causal.get_input_embeddings().weight[model.pad_id:].detach().cpu().clone()
    torch.save(sd, path)
