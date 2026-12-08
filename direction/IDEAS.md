# Open questions, most useful first

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes about 5 s on a laptop CPU. Get the data once first (42 MB of FineWeb GPT-2 tokens): `python3 -I testbed/prepare_data.py` (`./reproduce.sh` does this too). The two base runs: nothing frozen (expected 4.0809) and the head frozen for the first 50% of training (expected 4.1998, a gap of +0.119):

`cd testbed && python3 ob.py --width 64 --layers 2 --steps 200 --lr 0.01 --elr 0.04 --tag ctl --out ../runs/ideas.jsonl && python3 ob.py --width 64 --layers 2 --steps 200 --lr 0.01 --elr 0.04 --freeze head --ffrac 0.5 --tag head_50 --out ../runs/ideas.jsonl`

The best published fix so far adds `--gmult head=0.25` to `head_50` (4.1584, +0.078).

1. **Fit the head in closed form at the unfreeze.** At step `int(ffrac * steps)` (the freeze check is near line 430 of `ob.py`), solve a least-squares or a few-step logistic fit of the head on the current body features from one batch, then continue training. Does it close more than half of the +0.119 gap, that is, reach below 4.141?
2. **Vocabulary size.** Add `--V 500`, `--V 4000` and `--V 8000` to both base runs and compare the gaps: does the head's share grow with the vocabulary? (`ctl` at `--V 4000` gives 4.812.)
3. **Why lower rates help.** Run `head_50` with `--gmult head=0.25`, `head=1` and `head=2` and `--diag 1`, and log the head's update norm and the loss for the first 20 steps after the unfreeze: is the gap from the body being disturbed by large head updates?
4. **Grown models.** Start with 2 blocks and add a third at 50% of training (zero-init output), then compare its gap with the frozen-block runs (`--freeze l0 --ffrac 0.5`, +0.0025). This needs a small change to the model setup in `ob.py`.
5. **Width.** Repeat both base runs at `--width 96` and `--width 128`, raising `--steps` so the printed tokens per weight (`tok/w`) stays at 2.1, and check whether the block gaps (`--freeze l0`, `--freeze l1`) stay below +0.03.
