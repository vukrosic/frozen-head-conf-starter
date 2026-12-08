"""Figure 2: training loss over the run (20-step moving average) for the never-frozen run and for each group frozen
for the first 50% of training, plus the head frozen 50% with the 0.25x head rate. (a) the loss; (b) the loss minus the
never-frozen run, which shows where each gap opens and how much of it closes after the unfreeze at step 100."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}
for l in open("runs/new.jsonl"):
    r = json.loads(l); R[r["tag"]] = r["curve"]
L = [("ctl", "never frozen", "black", "-"), ("head_50", "head frozen 50%", "#c44e52", "-"),
     ("fix_m025", "head frozen 50%, head lr x0.25", "#8172b3", "--"), ("emb_50", "embedding frozen 50%", "#dd8452", "-"),
     ("l1_50", "last block frozen 50%", "#4c72b0", "-"), ("l0_50", "first block frozen 50%", "#55a868", "-")]
steps = 10 + 4 * np.arange(len(R["ctl"]))  # centre of each 20-step window, every 4th window
c = np.array(R["ctl"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
for t, lab, col, ls in L:
    y = np.array(R[t])
    ax[0].plot(steps, y, ls, color=col, label=lab, lw=1.6)
    if t != "ctl": ax[1].plot(steps, y - c, ls, color=col, label=lab, lw=1.6)
for a in ax: a.axvline(100, color="gray", lw=0.8, ls=":"); a.set_xlabel("training step")
ax[0].set_ylim(3.9, 6.9); ax[0].set_ylabel("training loss (20-step mean)"); ax[0].set_title("(a) loss over training")
ax[0].legend(fontsize=7, frameon=False, loc="upper right")
ax[1].axhline(0, color="black", lw=0.8); ax[1].set_yscale("symlog", linthresh=0.05); ax[1].set_ylim(-0.03, 3)
ax[1].set_ylabel("loss minus never frozen"); ax[1].set_title("(b) gap over training (unfreeze at step 100)")
plt.tight_layout(); plt.savefig("figs/fig2_curves.png", dpi=150)
for t, *_ in L:
    y = np.array(R[t]) - c
    i100 = int(np.argmin(abs(steps - 98)))
    print(t, "gap@~98", round(y[i100], 3), "peak", round(y.max(), 3), "end", round(y[-1], 3))
