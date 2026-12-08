# QK-Norm Can Hurt Short Runs but Helps Long Ones

## Abstract

In small transformers, QK-norm can make short training runs worse and long runs better. QK-norm rescales queries and keys to unit size before attention. We asked after how many steps it starts to lower the loss at the best learning rate. We trained 2-layer Muon transformers with 41k-7.4M parameters for 25-2,000 steps, sweeping the learning rate with QK-norm on and off, using 1,952 stored runs and 91 new ones. With one head and 64-token windows, QK-norm raises the best loss at 16 of 17 width and length pairs of 100 steps or fewer. It starts to help between 71 and 227 steps, with no steady trend over width. After that the gain grows with steps and width, up to 0.27 lower loss at 800 steps. Wortsman et al. (2023) showed lower learning-rate sensitivity at one training length; we track the best loss across lengths. Four published stability fixes do not remove the short-run cost. Main limit: with 128-token windows the short-run cost is a tie, and with several heads it appears in only half the cells.

![](figs/fig1_main.png)

**Figure 1.** In short runs QK-norm costs loss or ties; in long runs it helps, by more as runs grow to 800 steps (the 2,000-step sweeps are coarse). Each point is one width and one training length. The y value is the best validation loss with QK-norm on minus the best with it off, each taken over its own learning-rate sweep (above 0: QK-norm hurts). Open circles: one of the two best learning rates sits at the end of its sweep, so the true best may be lower. (a) Main setting: one head, 64-token windows, 512 tokens per step, widths 16-96 (41k-419k parameters). (b) Second setting: 128-token windows, 1,024 tokens per step; one head at widths 32 and 64, heads of size 64 at widths 128 and 256 (92k-2.1M parameters). Width is the model dimension.

## 1 Introduction

Attention compares each query vector with each key vector by a dot product. If both vectors grow during training, the dot products grow with them and the softmax turns into a near one-hot choice; at large scale this is a known cause of loss spikes. QK-norm divides each query and key by its root-mean-square size (with a learned gain) before the dot product, so the logits cannot grow this way. For example, a query of size 3 and a key of size 4 pointing the same way give a logit of 12 without QK-norm; with it, the logit is set by the gains alone.

QK-norm is now common in large models. The closest study, Wortsman et al. (2023), shows in small proxies that it lowers the sensitivity of the final loss to the learning rate; each model there is trained for one length. Someone running short ablations, or deciding whether a small model needs QK-norm, needs a different number: at the best learning rate, after how many steps does QK-norm start to pay?

We measure this at each model's own best learning rate and find:

1. **With one head and 64-token windows, QK-norm costs loss in short runs.** At 25-100 steps it raises the best loss by 0.007-0.054 (median 0.025) in 16 of 17 cells, widths 16-112 (Section 3.1). The weakest cell is width 16 at 100 steps, where it helps by 0.012.
2. **The sign flips between 71 and 227 steps, and the flip point does not move steadily with width.** It sits at 71, 190, 219, 227 and 150 steps at widths 16, 32, 48, 64 and 96 (Section 3.2). Width 24 has not flipped by 200 steps (+0.002).
3. **After the flip the gain grows with steps and width.** At 400 steps QK-norm lowers the best loss by 0.000, 0.028 and 0.063 at widths 32, 48 and 96; with 128-token windows at 800 steps, by 0.078, 0.158 and 0.265 at widths 32, 64 and 128 (Section 3.3).
4. **The short-run cost depends on the setting.** With 128-token windows the width-64 model ties at 50 and 100 steps (-0.002, +0.002), and models with several heads are mixed (Section 3.4). **None of four published stability fixes removes the cost** where it appears (Section 3.5).

Who it is for: anyone running short small-scale ablations with QK-norm on, and anyone choosing whether a small model needs it. Closest paper: Wortsman et al. (2023).

## 2 Setup

**Model and optimizers.** A decoder-only transformer with 2 layers, RMSNorm, rotary position embeddings, optional QK-norm (RMS norm with a learned gain on each query and key head), a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps, update scaled by 0.2 sqrt(larger matrix side)) updates the block matrices; Adam updates the embeddings, the output head and the norm gains with the same learning rate. Cosine schedule with 5% linear warmup, decaying to 0.2 of the peak. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. All runs are on CPU.

**Two settings.** Main: one head, 64-token windows, batch 8 (512 tokens per step), widths 16-112 (41k-546k parameters), 25-800 steps, validation loss on 16,384 held-out tokens. Second: 128-token windows, batch 8 (1,024 tokens per step), one head up to width 96 and heads of size 64 above (width 128: 2 heads; 512: 8 heads), widths 32-512 (92k-7.4M parameters), 50-2,000 steps, validation on 65,536 tokens. Main-setting cells with 2-8 heads are reported separately (Section 3.4).

**Measure.** Learning rates come from one ladder with ratio 1.4 (mostly 0.0038 to 0.057). For each width, step count and QK-norm on or off, the best loss is the lowest validation loss over the sweep (3-17 learning rates). The gap is the best loss with QK-norm minus the best loss without. A cell is flagged when either best learning rate sits at the end of its sweep. The flip point of a width is the first step count after which the gap is negative and stays at or below +0.005 at every longer run, interpolated linearly in log steps between the last positive and the first negative point.

**Runs.** 1,952 runs are reused from earlier small-scale studies on the same code and data (best learning rate against training length, attention heads, batch size, the stability edge, z-loss). 91 are new, each on one server CPU thread: cells that place the flip point (widths 16-96 at 50-800 steps, main setting), short cells with 128-token windows (widths 64-256 at 50-100 steps), extra learning rates that move a best value off the sweep edge, and 2 reruns of stored runs, which match to 0.00001.

## 3 Results

### 3.1 Short runs: QK-norm costs 0.01-0.05

In the main setting, at 25-100 steps, the best loss with QK-norm is higher than without in 16 of 17 width x step cells (widths 16-112), by 0.007 (width 32, 25 steps) to 0.054 (width 96, 50 steps), median 0.025 (Figure 1a). The one exception is width 16 at 100 steps (-0.012). The cost is not a shift of the best learning rate: at width 64 and 50 steps both arms have their best at 0.021, and the QK-norm curve lies above the plain one at the 4 learning rates nearest the best (Figure 3a).

### 3.2 Where the sign flips

The gap falls with training length at every width and crosses zero between 71 and 227 steps (Figure 1a): 71 at width 16, 190 at width 32, 219 at width 48, 227 at width 64 and 150 at width 96. The flip point rises from width 16 to 64 and falls again at width 96, so it shows no steady trend with width (Figure 2a). The weakest flip point is width 32, whose gap stays within 0.002 of zero from 200 to 400 steps and turns clearly negative only at 800 steps (-0.026, best learning rate at the sweep edge). Width 24 is still +0.002 at 200 steps.

![](figs/fig2_width.png)

**Figure 2.** The flip point does not move steadily with width, but the gain after it grows with width. Gap (best loss with QK-norm minus without) against width at fixed training lengths; open circles as in Figure 1. (a) Main setting, one head. (b) Second setting; the 200-step sweeps are shared with an earlier z-loss study on the same runs.

### 3.3 Long runs: the gain grows with steps and width

Past the flip point the gain grows with both training length and width. In the main setting at 400 steps QK-norm lowers the best loss by 0.000, 0.028 and 0.063 at widths 32, 48 and 96 (Figure 2a); at width 64 by 0.016 at 300 steps and 0.029 at 334 steps. With 128-token windows the gain at 800 steps is 0.078, 0.158 and 0.265 at widths 32, 64 and 128 (Figure 2b), and at 200 steps it grows from -0.003 at width 32 to 0.051 at width 512. The 2,000-step sweeps are coarser (5 learning rates) with best values at the sweep edge; there the gain is 0.10-0.14, smaller than at 800 steps for widths 64 and 128, so we claim growth only up to 800 steps. At width 64 and 334 steps the advantage sits at the best learning rate (0.029 lower there, within 0.015 at its neighbours; Figure 3b).

![](figs/fig3_lr.png)

**Figure 3.** The cost at 50 steps holds at every learning rate near the best; the gain at 334 steps sits at the best learning rate. Validation loss against learning rate at width 64 (238k parameters), main setting, QK-norm off (red) and on (blue). (a) 50 steps. (b) 334 steps.

### 3.4 Where the short-run cost does not appear

**Longer windows.** With 128-token windows and 1,024 tokens per step, the single-head width-64 model ties at 50 steps (-0.002) and 100 steps (+0.002, best at the sweep edge), and QK-norm wins from 200 steps on (Figure 1b). At width 32 the gap is +0.003 at 200 steps. The main setting at the same width costs 0.027 at both 50 and 100 steps. The two settings differ in window length, tokens per step and validation set, so we cannot say which of these removes the cost.

**Several heads.** In 10 short cells with 2-8 heads, QK-norm is worse in 5 and better in 5 (Table 1). With 2 heads of size 64 at width 128 it helps by 0.052 at 25 steps and is within 0.008 at 50 and 100 steps; with 8 heads of size 16 at the same width it costs 0.024 at 100 steps. At width 256 with 4 heads and 128-token windows it helps by 0.144 at 50 steps.

**Table 1.** Gap (best loss with QK-norm minus without) in short cells with more than one head. Main: 64-token windows; second: 128-token windows. E: a best learning rate at the sweep edge.

| Setting | Width | Heads (size) | Steps | Gap |
|---|---|---|---|---|
| main | 32 | 2 (16) | 100 | -0.013 |
| main | 64 | 4 (16) | 100 | +0.013 |
| main | 128 | 2 (64) | 25 | -0.052 |
| main | 128 | 2 (64) | 50 | +0.008 |
| main | 128 | 2 (64) | 100 | +0.002 |
| main | 128 | 8 (16) | 100 | +0.024 |
| main | 160 | 2 (80) | 50 | -0.036 |
| second | 128 | 2 (64) | 50 | -0.012 |
| second | 128 | 2 (64) | 100 | +0.007 E |
| second | 256 | 4 (64) | 50 | -0.144 E |

### 3.5 Published fixes do not remove the short-run cost

We scored four published stability fixes on the same sweeps (Table 2; details in the baselines folder). For each we report how much it changes the best loss without QK-norm, and what the QK-norm gap becomes with the fix on. At 100 steps a longer warmup (20% instead of 5%), a fixed output-head learning rate of 0.01 and a width-scaled Muon step leave QK-norm more than 0.004 worse in 8 of 11 width cells. z-loss at the PaLM strength moves the best loss by at most 0.008 and the QK-norm gap by at most 0.009 at 200 steps.

**Table 2.** Published fixes on the QK-norm question. Change: best loss with the fix minus without, QK-norm off (negative: the fix helps). Gap: best loss with QK-norm minus without, with the fix on (in brackets: without the fix).

| # | Fix | Source | Cells | Change | Gap with fix (plain) |
|---|---|---|---|---|---|
| 1 | QK-norm | Henry et al. 2020 | 57 cells | (this paper) | -0.265 to +0.054 |
| 2 | warmup 20% | Wortsman et al. 2023 | widths 16, 32, 64; 100 steps | -0.028 to +0.030 | -0.001 to +0.022 (-0.012 to +0.027) |
| 3 | z-loss 1e-4 | Chowdhery et al. 2022 | widths 32-512; 200 steps | +0.000 to +0.008 | -0.053 to +0.004 (-0.051 to +0.003) |
| 4 | head lr 0.01 | Everett et al. 2024 | widths 16, 32, 64; 100 steps | -0.025 to +0.234 | +0.004 to +0.031 (-0.012 to +0.027) |
| 5 | width-scaled Muon step | Yang et al. 2023 | widths 16-96; 100 steps | -0.073 to +0.189 | -0.002 to +0.032 (-0.012 to +0.026) |

Row 5 multiplies the Muon step by sqrt(64 / smaller matrix side), which is 1 at width 64, so width 64 is left out of that row.

## 4 Related work

**Closest paper.** Wortsman et al. (2023) train small transformers at many learning rates and show that QK-layernorm removes attention-logit growth and lowers the sensitivity of the final loss to the learning rate; each model is trained for one length. We hold the learning rate at its best for every length and find that the effect of QK-norm on the best loss changes sign with length in single-head models with short windows, and grows with length everywhere we measured.

**QK-norm.** Henry et al. (2020) introduced query-key normalization for translation; Dehghani et al. (2023) used it to train a 22B-parameter vision transformer stably. Anson and Aitchison (2025) control how fast the query and key weights change instead of normalizing them. Tao et al. (2026) report that an alternative, QK-MAP, beats QK-norm at 190M-7B parameters. Kimi Team (2025) cap attention logits with QK-clip.

**Other stability fixes.** z-loss (Chowdhery et al., 2022), longer warmup (Wortsman et al., 2023), per-layer learning rates (Everett et al., 2024) and width-scaled updates (Yang et al., 2023) target related failures; Table 2 scores them here. Muon (Jordan et al., 2024; Liu et al., 2025) updates the block matrices in all runs.

## 5 Limits and open questions

- **Setting.** The short-run cost holds with one head and 64-token windows. With 128-token windows (width 64) it is a tie, and with several heads it appears in 5 of 10 cells. Which factor removes it (window length, tokens per step, head count or head size) is not separated.
- **Depth and scale.** All models have 2 layers and at most 7.4M parameters. Nothing is repeated on a GPU.
- **Single runs.** Each number comes from one run per learning rate; gaps under about 0.01 may be noise. The width-64 gain at 334 steps rests on the best learning rate alone.
- **Coarse long sweeps.** The 2,000-step sweeps have 5 learning rates and best values at the edge, so growth of the gain is claimed only up to 800 steps.
- **Missing cells.** Two cells have a QK-norm arm at one learning rate only (runs of 43-86 s, too slow to sweep on one CPU thread): width 64 at 600 steps (main) and width 256 at 100 steps (128-token windows). That single QK-norm run is already 0.089 and 0.079 below the best plain run, an upper bound on the gap that agrees with claims 3 and 4, but the cells are left out of the figures. Widths 80 and 112 have one short step count each, so no flip point.
- **One schedule.** All runs use one cosine schedule with 5% warmup; another schedule may move the flip point.

Open questions with run commands are in the direction folder (IDEAS).

## References

- Anson, B. and Aitchison, L. Controlling changes to attention logits. arXiv:2511.21377, 2025.
- Chowdhery, A., Narang, S., Devlin, J., et al. PaLM: Scaling language modeling with pathways. arXiv:2204.02311, 2022.
- Dehghani, M., Djolonga, J., Mustafa, B., et al. Scaling vision transformers to 22 billion parameters. arXiv:2302.05442, 2023.
- Everett, K., Xiao, L., Wortsman, M., et al. Scaling exponents across parameterizations and optimizers. arXiv:2407.05872, 2024.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020. arXiv:2010.04245.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Kimi Team. Kimi K2: Open agentic intelligence. arXiv:2507.20534, 2025.
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Tao, et al. Large language models without QK-normalization. arXiv:2611.10560, 2026.
- Wortsman, M., Liu, P. J., Xiao, L., Everett, K., Alemi, A., Adlam, B., et al. Small-scale proxies for large-scale Transformer training instabilities. arXiv:2309.14322, 2023.
- Yang, G., Simon, J. B., and Bernstein, J. A spectral condition for feature learning. arXiv:2310.17813, 2023.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
