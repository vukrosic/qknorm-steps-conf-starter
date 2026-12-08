"""QK-norm on vs off at each model's best learning rate, against training steps and width.

    python3 analysis/crossover.py            # reads runs/index_rows.jsonl + runs/new.jsonl, writes runs/summary.json and figs/

Profile: for every (setting, width, steps, QK-norm on/off) keep the lowest validation loss over the learning-rate sweep.
Gap = best loss with QK-norm minus best loss without (positive = QK-norm hurts). A point is flagged when either best
learning rate sits at the edge of its sweep.
"""
import json, math, os, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF = json.load(open(os.path.join(ROOT, "runs", "defaults.json")))
FREE = {"d", "steps", "lr", "qk_norm", "heads", "seq", "batch", "layers", "eval_tokens", "data"}
# settings: name -> fixed values (everything else at the testbed default)
FAMS = {
    "main": dict(layers=2, heads=1, seq=64, batch=8, eval_tokens=16384),     # 512 tokens per step
    "long": dict(layers=2, seq=128, batch=8, eval_tokens=65536),             # 1,024 tokens per step
    "main_mh": dict(layers=2, seq=64, batch=8, eval_tokens=16384),           # main setting, 2 or more heads only
}
EXTRA = {   # published fixes scored as baselines (one knob changed from the plain recipe): setting, knob, value
    "warmup 20%": ("main", "warmup", 0.2), "z-loss 1e-4": ("long", "zloss", 0.0001),
    "head lr 0.01": ("main", "head_lr", 0.01), "width-scaled Muon step": ("main", "muon_scale", "ratio"),
}


def load():
    rows = []
    for f in ("runs/index_rows.jsonl", "runs/new.jsonl"):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        for l in open(p):
            r = json.loads(l)
            k = r.get("knobs") or r.get("config")
            if r.get("val_loss") is None or k is None:
                continue
            k = dict(k); k["data"] = "fineweb_v1024"
            rows.append((k, 9.9 if r.get("diverged") else r["val_loss"], r.get("src", "new:" + r.get("tag", ""))))
    return rows


def same(k, fixed, extra=None):
    for a, v in DEF.items():
        if a in ("seed", "data", "tag", "out", "threads", "device", "diag", "diag_every", "weight_stats", "curve_points",
                 "eval_every", "compile", "ns_dtype", "muon_batch", "sync_every", "autocast_dummy"):
            continue
        want = fixed.get(a, v)
        if extra and a == extra[0]:
            want = extra[1]
        if a in FREE and a not in fixed and not (extra and a == extra[0]):
            continue
        got = k.get(a, v)
        if isinstance(want, float) or isinstance(got, float):
            try:
                if abs(float(got) - float(want)) > 1e-9:
                    return False
                continue
            except (TypeError, ValueError):
                pass
        if got != want and str(got) != str(want):
            return False
    return True


def profile(rows, fixed, extra=None):
    g = collections.defaultdict(dict)
    for k, v, src in rows:
        if same(k, fixed, extra):
            key = (k["d"], k["steps"], int(k["qk_norm"]), int(k["heads"]))
            lr = round(float(k["lr"]), 6)
            if lr not in g[key] or v < g[key][lr][0]:
                g[key][lr] = (v, src)
    out = {}
    for key, s in g.items():
        lrs = sorted(s)
        b = min(lrs, key=lambda x: s[x][0])
        out[key] = dict(loss=s[b][0], lr=b, n=len(lrs), edge=(len(lrs) < 3 or b in (lrs[0], lrs[-1])),
                        curve=[(x, s[x][0]) for x in lrs], new=sum(1 for x in lrs if s[x][1].startswith("new:")))
    return out


def gaps(P):
    out = []
    for (d, st, q, h), a in P.items():
        if q == 1 and (d, st, 0, h) in P:
            b = P[(d, st, 0, h)]
            if a["n"] >= 3 and b["n"] >= 3:
                out.append(dict(d=d, steps=st, gap=round(a["loss"] - b["loss"], 4), on=a["loss"], off=b["loss"],
                                lr_on=a["lr"], lr_off=b["lr"], edge=a["edge"] or b["edge"], n=a["n"] + b["n"],
                                new=a["new"] + b["new"], heads=h))
    return sorted(out, key=lambda r: (r["d"], r["steps"]))


def crossing(pts):
    """Steps where the gap first turns negative and stays <= 0.005 at all longer runs; log-linear interpolation."""
    pts = sorted(pts, key=lambda r: r["steps"])
    for i, r in enumerate(pts):
        if r["gap"] < 0 and all(p["gap"] <= 0.005 for p in pts[i:]) and i > 0 and pts[i - 1]["gap"] > 0:
            a, b = pts[i - 1], r
            t = a["gap"] / (a["gap"] - b["gap"])
            return round(math.exp(math.log(a["steps"]) + t * (math.log(b["steps"]) - math.log(a["steps"])))), a["steps"], b["steps"]
    return None


def main():
    rows = load()
    S = {}
    for name, fx in FAMS.items():
        P = profile(rows, fx)
        if name == "main_mh":
            P = {k: v for k, v in P.items() if k[3] > 1}
        G = gaps(P)
        byd = collections.defaultdict(list)
        for r in G:
            byd[(r["d"], r["heads"])].append(r)
        cross = {d: crossing(v) for d, v in byd.items()}
        S[name] = dict(fixed=fx, gaps=G, crossing={f"{d[0]}/{d[1]}": c for d, c in cross.items()},
                       curves={f"{d}_{st}_{q}_{h}": v["curve"] for (d, st, q, h), v in P.items()})
    # baselines on the main setting: each fix, QK-norm off, vs the plain recipe without QK-norm (same width and steps)
    B = {}
    for name, (fam, *ex) in EXTRA.items():
        Pm = profile(rows, FAMS[fam])
        Px = profile(rows, FAMS[fam], ex)
        res = []
        for (d, st, q, h), a in Px.items():
            if name == "width-scaled Muon step" and d == 64:
                continue   # sqrt(64 / min dim) = 1 at width 64: same runs as the plain recipe
            if q == 0 and (d, st, 0, h) in Pm and a["n"] >= 3 and Pm[(d, st, 0, h)]["n"] >= 3:
                res.append(dict(d=d, steps=st, change=round(a["loss"] - Pm[(d, st, 0, h)]["loss"], 4),
                                qk_gap_plain=round(Pm[(d, st, 1, h)]["loss"] - Pm[(d, st, 0, h)]["loss"], 4) if (d, st, 1, h) in Pm else None))
                if (d, st, 1, h) in Px and Px[(d, st, 1, h)]["n"] >= 3:
                    res[-1]["qk_gap_with_fix"] = round(Px[(d, st, 1, h)]["loss"] - a["loss"], 4)
        B[name] = sorted(res, key=lambda r: (r["d"], r["steps"]))
    S["baselines"] = B
    S["n_rows_used"] = sum(sum(len(c) for c in S[f]["curves"].values()) for f in FAMS)
    S["n_new"] = sum(1 for _ in open(os.path.join(ROOT, "runs", "new.jsonl")))
    json.dump(S, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
    for f in FAMS:
        print("==", f)
        for r in S[f]["gaps"]:
            print(f"  h{r['heads']} d{r['d']:<4} {r['steps']:>5} steps  gap {r['gap']:+.4f}  off {r['off']:.4f}@{r['lr_off']:.4g}  on {r['on']:.4f}@{r['lr_on']:.4g}  n={r['n']}{'  EDGE' if r['edge'] else ''}{'  new' if r['new'] else ''}")
        print("  crossing:", S[f]["crossing"])
    for n, v in B.items():
        print("baseline", n, v)


if __name__ == "__main__":
    main()
