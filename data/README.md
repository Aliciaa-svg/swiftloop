# Data

Each split is a JSON list of `{"question": str, "answer": str, ...}` (extra keys such as `steps` are ignored):

| split | file | problems | source |
|---|---|---|---|
| `valid` | `gsm_valid.json` | 500 | GSM8K-Aug validation (Internalize-CoT), used for threshold selection |
| `test` | `gsm_test.json` | 1319 | GSM8K test (Internalize-CoT; same problems as `zen-E/GSM8k-Aug` test) |
| `gsmhard` | `ood_gsmhard.json` | 1319 | `reasoning-machines/gsm-hard` |
| `svamp` | `ood_svamp.json` | 1000 | `ChilleD/SVAMP`, train + test |
| `multiarith` | `ood_multiarith.json` | 180 | `ChilleD/MultiArith`, test |

Build them with

```bash
python -m swiftloop.lotus.prepare_data --out data
```
