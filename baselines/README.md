# Baselines: groups that start late, and unfreeze fixes

Score on this pack's test: validation loss after 200 steps (lower is better), width 64, 2 layers, vocabulary 1,999. Never frozen: 4.0809. Head frozen for the first 50%, then unfrozen at once: 4.1998.

| # | Method | Source (arXiv) | What it changes | How to run it here | Val loss |
|---|---|---|---|---|---|
| 1 | Fixed classifier (head never trained) | Hoffer et al. 2018 (arXiv:1801.04540) | head stays at its random init | `--freeze head --ffrac 1.0` | 5.4277 |
| 2 | Frozen random block, reservoir | Shen et al. 2021 (arXiv:2012.15045) | first block stays at its random init | `--freeze l0 --ffrac 1.0` | 4.0950 |
| 3 | Gradual unfreezing | Howard and Ruder 2018 (arXiv:1801.06146) | head frozen 50%, its step ramps 0 to 1 over 20% | `--freeze head --ffrac 0.5 --framp 0.2` | 4.1675 |
| 4 | Re-warm the learning rate | Gupta et al. 2023 (arXiv:2308.04014) | head frozen 50%, all rates re-warm over 5% at the unfreeze | `--freeze head --ffrac 0.5 --restart 0.5 --rcool1 0 --rewarm 0.05` | 4.1875 |
| 5 | Discriminative per-group rate | Howard and Ruder 2018 (arXiv:1801.06146) | head frozen 50%, head step x0.25 | `--freeze head --ffrac 0.5 --gmult head=0.25` | 4.1584 |

All rows run `testbed/ob.py --width 64 --layers 2 --steps 200 --lr 0.01 --elr 0.04` plus the flags shown; grid.jsonl holds the exact commands and expected values. Best combination so far: row 5 with `--elr 0.08`, 4.1532 (40% of the head gap).
