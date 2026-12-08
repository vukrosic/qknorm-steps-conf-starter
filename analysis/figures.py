"""Figures from runs/summary.json (run analysis/crossover.py first).

    python3 analysis/figures.py
"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(P, "runs", "summary.json")))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
cm = plt.get_cmap("viridis")


def by_width(gaps, min_pts=1):
    out = {}
    for r in gaps:
        out.setdefault((r["d"], r["heads"]), []).append(r)
    return {k: sorted(v, key=lambda r: r["steps"]) for k, v in sorted(out.items()) if len(v) >= min_pts}


def panel(ax, gaps, title, min_pts=2):
    W = by_width(gaps, min_pts)
    ds = sorted({k[0] for k in W})
    for (d, h), v in W.items():
        c = cm(0.9 * ds.index(d) / max(1, len(ds) - 1))
        x = [r["steps"] for r in v]; y = [r["gap"] for r in v]
        ax.plot(x, y, "-", color=c, lw=1.2, label=f"width {d}")
        for r in v:
            ax.plot(r["steps"], r["gap"], "o", ms=4, mfc="white" if r["edge"] else c, mec=c)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("training steps")
    ax.set_ylabel("QK-norm on minus off\n(best loss; > 0: QK-norm hurts)")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=6, frameon=False, ncol=2)


fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
panel(ax[0], S["main"]["gaps"], "(a) 64-token windows, one head, widths 16-96")
panel(ax[1], S["long"]["gaps"], "(b) 128-token windows, widths 32-256")
fig.tight_layout()
fig.savefig(os.path.join(P, "figs", "fig1_main.png"), dpi=200)

# Figure 2: gap against width at fixed step counts
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for a, fam, steps_list, title in ((ax[0], "main", (50, 100, 200, 400), "(a) 64-token windows, one head"),
                                  (ax[1], "long", (50, 100, 200, 800), "(b) 128-token windows")):
    for i, st in enumerate(steps_list):
        v = sorted([r for r in S[fam]["gaps"] if r["steps"] == st], key=lambda r: r["d"])
        if not v:
            continue
        c = plt.get_cmap("plasma")(0.85 * i / max(1, len(steps_list) - 1))
        a.plot([r["d"] for r in v], [r["gap"] for r in v], "-", color=c, lw=1.2, label=f"{st} steps")
        for r in v:
            a.plot(r["d"], r["gap"], "o", ms=4, mfc="white" if r["edge"] else c, mec=c)
    a.axhline(0, color="k", lw=0.7); a.set_xscale("log", base=2)
    a.set_xlabel("width (model dimension)"); a.set_ylabel("QK-norm on minus off")
    a.set_title(title, fontsize=8); a.legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(P, "figs", "fig2_width.png"), dpi=200)

# Figure 3: loss against learning rate, one width, short and long run
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
C = S["main"]["curves"]
for a, key, title in ((ax[0], "64_50", "(a) width 64, 50 steps"), (ax[1], "64_334", "(b) width 64, 334 steps")):
    for q, c, lab in ((0, "#c44e52", "QK-norm off"), (1, "#4c72b0", "QK-norm on")):
        k = f"{key}_{q}_1"
        if k in C:
            xs = [x for x, y in C[k] if y < 9]; ys = [y for x, y in C[k] if y < 9]
            a.plot(xs, ys, "o-", ms=3, color=c, label=lab)
    a.set_xscale("log"); a.set_xlabel("learning rate"); a.set_ylabel("validation loss")
    lo = min(y for q in (0, 1) for x, y in C.get(f"{key}_{q}_1", []))
    a.set_ylim(lo - 0.02, lo + 0.35); a.set_xlim(0.002, 0.15); a.set_title(title, fontsize=8); a.legend(fontsize=6, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(P, "figs", "fig3_lr.png"), dpi=200)
print("wrote figs/fig1_main.png, fig2_width.png, fig3_lr.png")
