"""Figure 1: (a) validation-loss gap to the never-frozen run against the fraction of training a group stays frozen,
per group; (b) the head frozen for the first 50%, under each published unfreeze fix."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}
for l in open("runs/new.jsonl"):
    r = json.loads(l); R[r["tag"]] = r["val"]
c = R["ctl"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
G = [("head", "output head (127,936 params)", "#c44e52", ["head_0.1", "head_0.25", "head_50", "head_0.75", "head_1.0"], [.1, .25, .5, .75, 1.0]),
     ("emb", "embedding (127,936 params)", "#dd8452", ["emb_0.25", "emb_50", "emb_1.0"], [.25, .5, 1.0]),
     ("l1", "last block (48,640 params)", "#4c72b0", ["l1_50", "l1_1.0"], [.5, 1.0]),
     ("l0", "first block (48,640 params)", "#55a868", ["l0_50", "l0_1.0"], [.5, 1.0])]
for _, lab, col, tags, fr in G:
    ax[0].plot([0] + fr, [0] + [R[t] - c for t in tags], "o-", color=col, label=lab, lw=2)
ax[0].set_yscale("symlog", linthresh=0.02); ax[0].set_xlabel("fraction of training frozen (then unfrozen)")
ax[0].set_ylabel("val loss minus never frozen"); ax[0].set_title("(a) cost of a late start, per group"); ax[0].legend(fontsize=7, frameon=False)
F = [("head_50", "at once"), ("fix_m2", "head\nlr x2"), ("fix_rewarm05", "re-warm\nall lr"), ("fix_ramp02", "gradual\nramp 20%"),
     ("fix_m025", "head\nlr x0.25"), ("fix_m025_e08", "x0.25,\nAdam .08")]
ys = [R[t] - c for t, _ in F]
ax[1].bar(range(len(F)), ys, color=["#c44e52"] + ["#8172b3"] * 5)
for i, y in enumerate(ys): ax[1].text(i, y + 0.004, f"+{y:.3f}", ha="center", fontsize=8)
ax[1].set_xticks(range(len(F))); ax[1].set_xticklabels([l for _, l in F], fontsize=8)
ax[1].set_ylabel("val loss minus never frozen"); ax[1].set_title("(b) head frozen 50%: published fixes")
plt.tight_layout(); plt.savefig("figs/fig1_main.png", dpi=150)
print({k: round(v - c, 4) for k, v in R.items()})
