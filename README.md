# SwiftLoop: Selective Refinement for Adaptive Implicit Reasoning in Looped Transformers

## Installation

The two settings pin different `transformers` versions, so use one environment for each.

```bash
pip install -r requirements-lotus.txt     # LOTUS
pip install -r requirements-prefill.txt   # Ouro / Huginn
```


## Implicit reasoning (LOTUS)

Models: `codi1b`, `codi3b` (CODI-style, a LoRA checkpoint on Llama-3.2-1B/3B-Instruct) and `lotus3b`
(`yingfanbot/gsm-lotus-llama3b`). Six blocks of 25 latents are refined for six loops.

```bash
python -m swiftloop.lotus.prepare_data --out data
```

Training the CODI-style models (GSM8K-Aug, 2 GPUs, global batch 128):

```bash
torchrun --nproc_per_node 2 -m swiftloop.lotus.train --preset 1b --out runs/train_codi1b
torchrun --nproc_per_node 2 -m swiftloop.lotus.train --preset 3b --out runs/train_codi3b
```

SwiftLoop, with `C="--model codi1b --ckpt runs/train_codi1b/lora_epoch10.pt"` (or `--model codi3b --ckpt
.../lora_epoch8.pt`, or `--model lotus3b`):

```bash
python -m swiftloop.lotus.main dump   $C                          # dense run on GSM8K valid: states, K/V targets
python -m swiftloop.lotus.main labels $C --kind ig                # impact labels (--kind exact for counterfactuals)
python -m swiftloop.lotus.main fit    $C --kind reus              # reus | ig | exact
python -m swiftloop.lotus.main sweep  $C --kind reus              # threshold grid on GSM8K valid
python -m swiftloop.lotus.main select $C --kind reus --extend     # threshold for the tolerance eta
python -m swiftloop.lotus.main eval   $C --kind reus --split test # test | svamp | multiarith | gsmhard
```

Labels can be sharded with `--start/--end`. Outputs are written to `runs/<model>` (`--out` to change). Computation is
reported as loops per latent position, excluding the initialization pass.

## Recurrent prompt prefilling

Models: `ouro` (`ByteDance/Ouro-1.4B`, 4 recurrent steps) and `huginn` (`tomg-group-umd/huginn-0125`, 32 steps).
Tasks: `winogrande`, `arc_challenge`, `hellaswag`, evaluated with lm-eval. Only context tokens are frozen.

```bash
T="--model huginn --task arc_challenge"
python -m swiftloop.prefill.main labels $T --kind reus            # run first; ig / exact label the same rows
python -m swiftloop.prefill.main labels $T --kind ig              # --kind exact for counterfactuals
python -m swiftloop.prefill.main fit    $T --kind reus            # reus | ig | exact
python -m swiftloop.prefill.main sweep  $T --kind reus            # held-out training documents
python -m swiftloop.prefill.main select $T --kind reus --extend
python -m swiftloop.prefill.main eval   $T                        # dense reference
python -m swiftloop.prefill.main eval   $T --kind reus
```

Outputs are written to `runs/<model>/<task>`. Computation is reported as recurrent steps per context token.

## Layout

```
swiftloop/
  policy/    features, predictor, cross-validated fitting, freezing policy, threshold selection
  engine/    freezing engine shared by all models (K/V reuse, frozen states, active-position accounting)
  lotus/     implicit reasoning with LOTUS (CODI-style LOTUS-1B / 3B and the Coconut-style LOTUS-3B)
  prefill/   recurrent prompt prefilling with Ouro-1.4B and Huginn-0125
data/        evaluation splits for LOTUS (see data/README.md)
```

## Acknowledgements

This code builds on [LOTUS](https://github.com/yingfan-bot/lotus) (MIT License): the looped latent-reasoning setup,
the LOTUS-3B checkpoint, answer parsing and the evaluation splits follow its implementation, which adapts
[Coconut](https://github.com/facebookresearch/coconut) (MIT License). The CODI-style models follow the training
objective and recipe of [CODI](https://github.com/zhenyi4/codi). GSM8K-Aug is from
[Internalize CoT](https://github.com/da03/Internalize_CoT_Step_by_Step), and the prefill evaluation uses
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).