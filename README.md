<!-- starter-top:start -->
# A Late-Started Output Head Costs Far More Than a Late-Started Block

**Paper starter** · LLM architecture · no GPU needed · reproduce check: 9 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** If one group of a small language model starts training late, which group costs the most, and do the published unfreeze fixes close the gap?

**Result:** Frozen for the first half, the output head costs +0.119 validation loss against +0.0025 for the first block, and the best published fix (a 0.25x head rate after unfreezing) recovers 40% of the head gap.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/frozen-head-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/frozen-head-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/frozen-head-conf-starter
cd frozen-head-conf-starter
pip install -r requirements.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Run every command from `testbed/`; each run appends one JSON line to `--out` and takes about 5 s on a laptop CPU. Get the data once first (42 MB of FineWeb GPT-2 tokens): `python3 -I testbed/prepare_data.py` (`./reproduce.sh` does this too). The two base runs: nothing frozen (expected 4.0809) and the head frozen for the first 50% of training (expected 4.1998, a gap of +0.119):

`cd testbed && python3 ob.py --width 64 --layers 2 --steps 200 --lr 0.01 --elr 0.04 --tag ctl --out ../runs/ideas.jsonl && python3 ob.py --width 64 --layers 2 --steps 200 --lr 0.01 --elr 0.04 --freeze head --ffrac 0.5 --tag head_50 --out ../runs/ideas.jsonl`

The best published fix so far adds `--gmult head=0.25` to `head_50` (4.1584, +0.078).

**Fit the head in closed form at the unfreeze.** At step `int(ffrac * steps)` (the freeze check is near line 430 of `ob.py`), solve a least-squares or a few-step logistic fit of the head on the current body features from one batch, then continue training. Does it close more than half of the +0.119 gap, that is, reach below 4.141?

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "A Late-Started Output Head Costs Far More Than a Late-Started Block".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Frozen for the first half, the output head costs +0.119 validation loss against +0.0025 for the first block, and the best published fix (a 0.25x head rate after unfreezing) recovers 40% of the head gap.

| Path | What it is |
|---|---|
| `PAPER.md, PAPER.pdf` | Paper source and the paper (two-column ICML preprint). |
| `direction/` | The question and findings (DIRECTION.md), closest papers (LITERATURE.md), next ideas (IDEAS.md). |
| `baselines/` | Published methods to compare against and how they score here. |
| `testbed/` | Training and evaluation code. |
| `runs/` | Every run of the study, one JSON row each. |
| `analysis/` | Scripts that turn runs into the tables and figures. |
| `figs/` | Figures used in the paper. |
| `grid.jsonl, reproduce.sh` | The check protocol: reruns the grid and compares each result with the study's row. |
| `paper/, paper-conf/` | PDF build script and arXiv source. |

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
