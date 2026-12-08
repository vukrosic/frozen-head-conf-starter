"""Figure 3: (a) head frozen for the first 50%, gap to the never-frozen run against the head's rate multiplier after the
unfreeze; (b) the never-frozen control's learning-rate sweep (Muon lr at Adam lr 0.04, Adam lr at Muon lr 0.01)."""
import json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = {}
for f in ["runs/source_results.jsonl", "runs/new.jsonl"]:
    for l in open(f):
        r = json.loads(l); S[r["tag"]] = r
c = S["ctl"]["val"]
M = [(0.1, "f_head_m01"), (0.25, "f_head_m025"), (0.5, "f_head_m05"), (1, "f_head_none"), (2, "f_head_m2"), (4, "f_head_m4"), (8, "f_head_m8")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].plot([m for m, _ in M], [S[t]["val"] - c for _, t in M], "o-", color="#c44e52", lw=2, label="head lr x multiplier from the unfreeze")
for t, lab, col in [("f_head_ramp02", "gradual ramp over 20%", "#4c72b0"), ("fix_rewarm05", "re-warm all rates over 5%", "#55a868"),
                    ("f_head_m025_ramp", "x0.25 plus 20% ramp", "#8172b3")]:
    ax[0].axhline(S[t]["val"] - c, color=col, ls="--", lw=1.2, label=lab)
ax[0].set_xscale("log", base=2); ax[0].set_xticks([m for m, _ in M]); ax[0].set_xticklabels([str(m) for m, _ in M]); ax[0].set_xlabel("head learning-rate multiplier after the unfreeze")
ax[0].set_ylabel("val loss minus never frozen"); ax[0].set_title("(a) head frozen 50%: the head's rate after the unfreeze")
ax[0].legend(fontsize=7, frameon=False)
mu = sorted((S[t]["args"]["lr"], S[t]["val"]) for t in S if (t.startswith("t_lr") and "e" not in t[4:] and not t.endswith("rep")) or t == "sz_w64l2_200")
ad = sorted((S[t]["args"]["elr"], S[t]["val"]) for t in ["t_lr01e03", "t_lr01", "t_lr01e055"])
ax[1].plot([x for x, _ in mu], [y for _, y in mu], "o-", color="#4c72b0", lw=2, label="Muon lr (Adam lr 0.04)")
ax[1].plot([x for x, _ in ad], [y for _, y in ad], "s-", color="#dd8452", lw=2, label="Adam lr (Muon lr 0.01)")
ax[1].plot([0.01], [c], "k*", ms=12, label="control used (4.0809)")
ax[1].set_xscale("log"); ax[1].set_xlabel("learning rate"); ax[1].set_ylabel("val loss, never frozen")
ax[1].set_title("(b) the control is at its best tested rates"); ax[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig("figs/fig3_rates.png", dpi=150)
print("mult", [(m, round(S[t]["val"] - c, 3)) for m, t in M]); print("muon", mu); print("adam", ad)
