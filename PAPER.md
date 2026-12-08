# A Late-Started Output Head Costs Far More Than a Late-Started Block

## Abstract

When one parameter group of a small language model is frozen at its random initialization for the first half of training and then unfrozen, the validation-loss cost depends almost entirely on which group it is: +0.0025 for the first transformer block, +0.019 for the last block, +0.067 for the embedding and +0.119 for the output head. We trained a 2-layer transformer (353,152 parameters) for 200 steps on GPT-2 tokens, freezing each group for 0-100% of training. The head's cost grows from +0.019 at 10% to +1.35 when it is never trained, while a first block that is never trained costs only +0.014. Five published fixes recover at most 40% of the head gap: lowering the head learning rate to 0.25x after unfreezing gives +0.072, gradual unfreezing gives +0.087, re-warming the learning rate gives +0.107, and a 2x catch-up rate makes it worse (+0.175). The closest work, Hoffer et al. (2018), found that a fixed classifier costs little in image classification; for a 1,999-token output layer we find the opposite. Limits: small scale, 200 steps, one width.

![](figs/fig1_main.png)

**Figure 1.** The output head is the group that cannot start late. (a) Validation loss minus the never-frozen run (4.0809) against the fraction of training the group stays frozen before it is unfrozen (symlog scale). (b) Head frozen for the first 50%, then unfrozen under each published fix. Settings: width 64, 2 layers, 4 heads, vocabulary 1,999, context 64, batch 16, 200 steps, Muon lr 0.01 on matrices, Adam lr 0.04 on embedding and head.

## 1 Introduction

Parts of a network often start training late. Progressive and staged training grows a model and adds new layers partway through; layer freezing saves compute by not updating some groups; reservoir models keep random layers fixed for the whole run (Shen et al. 2021); and fixed classifiers keep the output layer at a random or designed matrix (Hoffer et al. 2018). Each of these assumes the late or never-trained group can be made up for by the rest of the network. Which groups this holds for in a language model has not been measured side by side.

We ask: if one group of a small language model starts training late, which group costs the most, and do the published unfreeze fixes close the gap? We find:

1. **The head costs 48x more than the first block.** Frozen for the first 50% and then unfrozen, the first block costs +0.0025, the last block +0.019, the embedding +0.067 and the head +0.119 (Section 3.1).
2. **A random first block can stay random.** Never training the first block costs +0.014 and the last block +0.029; never training the embedding costs +0.160 and never training the head +1.35 (Section 3.1).
3. **Published fixes recover at most 40% of the head gap.** A 0.25x head learning rate after unfreezing is best (+0.072 to +0.078); gradual unfreezing gives +0.087; re-warming the whole schedule +0.107; a 2x catch-up rate +0.175 (Section 3.2).

Who it is for: anyone who grows, freezes or partially re-initializes a language model and has to decide which groups may start late.

## 2 Setup

**Model and data.** A pre-norm transformer with RMSNorm, RoPE, QK-norm and SwiGLU, no biases, untied embedding and head: width 64, 2 layers, 4 heads, 97,280 body parameters, plus a 127,936-parameter embedding and a 127,936-parameter head for a 1,999-token vocabulary (the 1,998 most frequent GPT-2 tokens, end-of-text, and one token for all others) on FineWeb text, context 64, batch 16, 200 steps (2.1 tokens per body weight).

**Optimizers.** Muon (lr 0.01, momentum 0.95) on hidden matrices, Adam (lr 0.04, betas 0.9/0.95) on embedding, head and gains; 5% warmup, 30% linear cooldown.

**Freezing.** A group's gradient is removed (Adam groups) or set to zero (Muon groups) until fraction f of the steps, so its weights stay at initialization; Adam's state for the embedding and head starts fresh at the unfreeze. Groups: first block (l0, 48,640 parameters), last block (l1), embedding, head. The score is the gap: validation loss minus the never-frozen run's 4.0809.

**Fixes for the head frozen to 50%.** Gradual unfreezing: the head's step is scaled from 0 to 1 over 20% of training (Howard and Ruder 2018). Re-warming: the whole learning-rate schedule warms up again over 5% or 2% of steps at the unfreeze (Gupta et al. 2023). Per-group rate: the head's step is multiplied by 2 or 0.25 (Howard and Ruder 2018), optionally with Adam lr 0.08.

**Runs.** 20 new runs (5.6-8.4 s each on one CPU thread, at most 2 at a time) and 21 earlier runs of the same code, used for the extra multipliers and ramps in Section 3.2.

## 3 Results

| Method | Validation loss | Gap to never frozen |
|---|---|---|
| Never frozen | 4.0809 | 0 |
| Head frozen 50%, unfrozen at once | 4.1998 | +0.119 |
| 1. Fixed classifier, head never trained (Hoffer et al. 2018) | 5.4277 | +1.347 |
| 2. Random first block never trained, reservoir (Shen et al. 2021) | 4.0950 | +0.014 |
| 3. Head frozen 50%, gradual unfreezing over 20% (Howard and Ruder 2018) | 4.1675 | +0.087 |
| 4. Head frozen 50%, re-warm all rates over 5% (Gupta et al. 2023) | 4.1875 | +0.107 |
| 5. Head frozen 50%, head rate x0.25 (discriminative rates, Howard and Ruder 2018) | 4.1584 | +0.078 |
| Same, Adam lr 0.08 | 4.1532 | +0.072 |
| Head frozen 50%, head rate x2 | 4.2561 | +0.175 |

**Table 1.** Validation loss after 200 steps; lower is better. A model trained for only the first 100 steps scores 4.2658, so the head frozen for 100 steps and then trained for 100 still beats stopping at 100 steps.

### 3.1 Which groups can start late

Frozen until 50%: first block +0.0025, last block +0.019, embedding +0.067, head +0.119. The head's gap grows faster than linearly in the frozen fraction: +0.019 at 10%, +0.046 at 25%, +0.119 at 50%, +0.290 at 75%, +1.347 at 100%. The embedding's grows from +0.027 at 25% to +0.160 at 100%. The two blocks never cost more than +0.029, even when never trained, so the remaining weights absorb a random block almost fully, and absorb a random head or embedding only partly.

### 3.2 The published fixes

Every fix that lowers the head's step after the unfreeze helps; every fix that raises it hurts. Multipliers 0.1 / 0.25 / 0.5 / 1 / 2 / 4 / 8 give gaps of +0.102 / +0.078 / +0.088 / +0.119 / +0.175 / +0.310 / +0.42 (the 0.1, 0.5, 4 and 8 rows are earlier runs). Gradual ramps over 20% and 40% give +0.087 and +0.094; combining the 0.25x rate with a 20% ramp gives +0.086. Re-warming the whole schedule gives +0.107 (5%) and +0.111 (2%), and costs +0.014 on its own when nothing was frozen. The best combination, 0.25x with Adam lr 0.08 on embedding and head, recovers 0.047 of the 0.119 gap (40%).

### 3.3 The gap opens at the unfreeze, not only during the freeze

Figure 2 follows the training loss through the run. While the head is frozen, its gap to the never-frozen run is large but flat (about +1.28 nats over steps 76-95). When it is unfrozen at the full rate, the loss first rises: the 20-step mean goes from 5.50 to 6.07 right after step 100, then falls. With the head rate at 0.25x there is no rise; the mean falls straight from 5.50, and the gap over steps 100-119 is +0.59 instead of +1.66. Both curves then close most of the gap but not all of it: +0.138 and +0.091 at the end, in training loss. The embedding's gap stays near +0.19 while frozen and shrinks to +0.08 after it is unfrozen, with no rise. The two blocks never open a gap above +0.09, and that only in the first 25 steps. So part of the head's cost comes from the first steps after the unfreeze, and that is the part the lower head rate removes.

![](figs/fig2_curves.png)

**Figure 2.** Training loss over the run, as a 20-step moving average, for the never-frozen run and each group frozen for the first 50% (dotted line: unfreeze at step 100). (a) The loss. (b) The loss minus the never-frozen run (symlog scale). The head at the full rate shows a rise right after the unfreeze; at 0.25x it does not. Same runs as Table 1; made by `analysis/fig2.py` from `runs/new.jsonl`.

### 3.4 The head's rate after the unfreeze, and the control's rates

Figure 3a plots the head-frozen gap against the head's rate multiplier from the unfreeze on. The gap is lowest at 0.25x (+0.078) and grows on both sides: +0.102 at 0.1x, where the head moves too little in the 100 steps left, and +0.175, +0.310 and +0.425 at 2x, 4x and 8x. Above 1x each doubling of the multiplier multiplies the gap by 1.4 to 1.8. The gradual 20% ramp (+0.087) and the 0.25x rate with the ramp on top (+0.086) land at the same level as 0.5x, and re-warming every rate (+0.107) does little better than no fix. So the useful knob is the size of the head's first steps, and the three published fixes differ mainly in how much they shrink them.

A gap can look large only because the control is badly tuned, so Figure 3b shows the control's own learning-rate sweep. Muon lr 0.01 with Adam lr 0.04 gives 4.0809, the lowest of the 8 Muon rates (0.007 to 0.15) and 3 Adam rates (0.03 to 0.055) tried; the neighbouring Muon rates 0.007 and 0.015 are within 0.006. Every frozen run uses these same rates, so each gap is measured from a tuned run.

![](figs/fig3_rates.png)

**Figure 3.** (a) Head frozen for the first 50%: validation loss minus the never-frozen run against the head's learning-rate multiplier after the unfreeze (log scale); dashed lines are the ramp and re-warm fixes. (b) Validation loss of the never-frozen run over its Muon rate (at Adam 0.04) and its Adam rate (at Muon 0.01); the star is the control used throughout. Made by `analysis/fig3.py` from `runs/source_results.jsonl` and `runs/new.jsonl`.

## 4 Related work

**Closest.** Hoffer et al. (2018) fixed the final classification layer of image classifiers at a random or Hadamard matrix and lost little accuracy, while saving its parameters. The gap this paper takes: in a language model with a 1,999-token output layer, a never-trained head costs +1.35 validation loss, and even a head that starts at 50% of training costs 48x more than a late first block; and a count of how much of that the published unfreeze fixes recover.

**Others.** Howard and Ruder 2018: gradual unfreezing and discriminative per-layer rates (ULMFiT). Shen et al. 2021: reservoir transformers with frozen random layers. Gupta et al. 2023: re-warming the learning rate for continued pre-training. Brock et al. 2017: FreezeOut, freezing early layers progressively during training.

## 5 Limits and open questions

All runs are small scale: one width (64), 2 layers, a 1,999-token vocabulary and 200 steps, on one CPU. Whether the head's share holds at a 50,000-token vocabulary, where the head is a larger part of the model, or at longer training, is not tested. No run above 20M parameters and no GPU check. Open questions are in direction/IDEAS.md.

## References

- Brock, A., Lim, T., Ritchie, J. M., and Weston, N. FreezeOut: Accelerate training by progressively freezing layers. arXiv:1706.04983, 2017.
- Gupta, K., Thérien, B., Ibrahim, A., Richter, M. L., Anthony, Q., Belilovsky, E., Rish, I., and Lesort, T. Continual pre-training of large language models: How to (re)warm your model? arXiv:2308.04014, 2023.
- Hoffer, E., Hubara, I., and Soudry, D. Fix your classifier: the marginal value of training the last weight layer. arXiv:1801.04540, 2018.
- Howard, J. and Ruder, S. Universal language model fine-tuning for text classification. arXiv:1801.06146, 2018.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024.
- Shen, S., Baevski, A., Morcos, A. S., Keutzer, K., Kiela, D., and Auli, M. Reservoir transformers. arXiv:2012.15045, 2021.
