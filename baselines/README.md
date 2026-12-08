# Baselines: published stability fixes, scored on the QK-norm question

Test: for each fix, take learning-rate sweeps with and without it (QK-norm off), and report
(1) best loss with the fix minus best loss without it (negative = the fix helps), and
(2) the QK-norm gap (best loss with QK-norm minus without) once the fix is on, next to the gap in the plain recipe.
A fix "removes the short-run cost of QK-norm" if the gap with the fix is at or below 0 where the plain gap is above 0.
Scored by `python3 analysis/crossover.py` (key `baselines` in `runs/summary.json`). All rows are reused runs from `runs/index_rows.jsonl`.

| # | Method | Source | Settings scored | Best loss change (QK-norm off) | QK-norm gap with the fix (plain recipe) |
|---|---|---|---|---|---|
| 1 | QK-norm (the method studied) | Henry et al. 2020 (arXiv:2010.04245); Dehghani et al. 2023 (arXiv:2302.05442) | 57 width x step cells, both settings | -0.265 to +0.054 | (it is the gap) |
| 2 | warmup 20% of steps instead of 5% | Wortsman et al. 2023 (arXiv:2309.14322) | widths 16, 32, 64; 100 steps; 512 tokens per step | -0.028 to +0.030 | -0.001 to +0.022 (-0.012 to +0.027) |
| 3 | z-loss, c = 1e-4 | Chowdhery et al. 2022, PaLM (arXiv:2204.02311) | widths 32-512; 200 steps; 1,024 tokens per step | +0.000 to +0.008 | -0.053 to +0.004 (-0.051 to +0.003) |
| 4 | output-head learning rate fixed at 0.01 | Everett et al. 2024 (arXiv:2407.05872) | widths 16, 32, 64; 100 steps; 512 tokens per step | -0.025 to +0.234 | +0.004 to +0.031 (-0.012 to +0.027) |
| 5 | width-scaled Muon step (x sqrt(64 / smaller matrix side)) | Yang, Simon and Bernstein 2023, spectral condition (arXiv:2310.17813) | widths 16, 24, 32, 48, 96; 100 steps; 512 tokens per step | -0.073 to +0.189 | -0.002 to +0.032 (-0.012 to +0.026) |
| | plain recipe (extra row) | this pack | all cells | 0 by definition | see Figure 1 |

Reading: no fix removes the short-run cost. At 100 steps the QK-norm gap stays above +0.004 in 8 of the 11 fix x width cells (rows 2, 4, 5).
z-loss leaves the gap within 0.009 of the plain gap at every width.
Row 5 is identical to the plain recipe at width 64 (the factor is 1), so width 64 is left out of that row.

Not scored (no runs yet; see direction/IDEAS.md):
- QK-clip, Kimi Team 2025 (arXiv:2507.20534): rescales query and key weights only when the attention logit passes a cap.
- QK-MAP, Tao et al. 2026 (arXiv:2611.10560): reported to beat QK-norm at 190M-7B parameters.
- Attention logit soft-capping, Gemma Team 2024 (arXiv:2408.00118).
