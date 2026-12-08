# Research direction

- Question (one sentence): If one group of a small language model starts training late, which group costs the most, and do the published unfreeze fixes close the gap?
- One-sentence result: Frozen for the first half, the output head costs +0.119 validation loss against +0.0025 for the first block, and the best published fix (a 0.25x head rate after unfreezing) recovers 40% of the head gap.
- Findings: 20 new runs plus 21 earlier ones; head gap +0.019 / +0.046 / +0.119 / +0.290 / +1.347 at 10 / 25 / 50 / 75 / 100% frozen; a never-trained first block costs +0.014; lower head rates help, higher ones hurt (x2: +0.175).
- Who it is for (one sentence): Anyone who grows, freezes or partially re-initializes a language model and has to decide which groups may start late.
- What is not shown yet: a fix that closes more than half the head gap, larger vocabularies, longer training, models above 20M parameters, a GPU check.
