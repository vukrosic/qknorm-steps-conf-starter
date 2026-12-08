# Open questions

Each can start the same day on a laptop CPU. Base command (main setting, one head, 512 tokens per step):

```bash
B="python3 testbed/train.py --data data/fineweb_v1024 --layers 2 --seq 64 --batch 8 --eval_tokens 16384 --out runs/new.jsonl"
```

Score every new sweep with `python3 analysis/crossover.py` (it reads `runs/new.jsonl` and prints each gap). Use 3 or more learning rates per arm around the best from Figure 1 and add one more whenever the best sits at the sweep edge.

1. **What makes multi-head models different?** With 2 heads of size 64 at width 128 QK-norm helps at 25 steps; with 8 heads of size 16 it costs 0.024 at 100 steps. Sweep width 128 at 50 and 100 steps with `--heads 1, 2, 4, 8` (head size 128 to 16) and width 64 with `--heads 1, 2, 4`. Pass bar for a head-size rule: the gap at 100 steps falls with head size in at least 3 of 4 head counts at both widths.
2. **Depth.** All runs have 2 layers. Repeat the width-64 sweeps at 50, 100, 200 and 400 steps with `--layers 4` and `--layers 8`. Changes claim 2 if the flip point moves by more than a factor of 2.
3. **Does the step count or the token count set the flip point?** Claim 2 rests on two widths. Run width 32 and 64 at 50, 100 and 200 steps with `--batch 4` and `--batch 16` (256 and 1,024 tokens per step) and compare the flip points. A steps rule predicts the same flip step at all three batch sizes; a tokens rule predicts flip steps in ratio 4:2:1.
4. **Schedule.** Replace the cosine schedule with warmup-stable-decay (`--sched wsd`) and rerun the width-64 sweeps at 100, 200 and 400 steps. Changes claim 2 if the flip point moves by more than 50 steps.
5. **Is the short-run cost the learned gain?** QK-norm starts every logit at a fixed scale set by the gains. Rerun width 64 at 50 steps with QK-norm and the gain initialised at 2 and 4 (code change in `testbed/model.py`). The cost is the gain scale if it falls below 0.005.
6. **QK-clip** (Kimi Team 2025, arXiv:2507.20534). Rescale query and key weights only when the largest logit passes a cap (code change). Pass bar: no short-run cost (gap at or below 0 at 50-100 steps) and at least half of the QK-norm gain at 400 steps.
7. **QK-MAP** (Tao et al. 2026, arXiv:2611.10560), reported to beat QK-norm at 190M-7B parameters. Score it on the Figure 1a cells as a sixth row of the baselines table.
8. **Past 800 steps.** The 2,000-step sweeps have 5 learning rates and best values at the edge. Rerun width 64 in the second setting (`--seq 128 --eval_tokens 65536`) at 2,000 and 4,000 steps with 7 learning rates from 0.0027 to 0.0148. Changes claim 3 if the gain at 2,000 steps exceeds the 0.158 seen at 800 steps.
