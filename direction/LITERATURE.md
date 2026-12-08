# Closest published work

Closest paper: Wortsman et al. 2023 (arXiv 2309.14322, Small-scale proxies for large-scale Transformer training instabilities): QK-layernorm removes attention-logit growth and makes final loss much less sensitive to the learning rate, measured across model sizes at one training length per model.

Gap this starter takes: how the effect of QK-norm on loss at each model's own best learning rate depends on run length: QK-norm loses in short runs and wins in long ones, the step count where the sign flips, and whether that step count moves with width or with tokens per step. None of the papers below reports a sign change with training length.

Verdict: PARTLY KNOWN. QK-norm as a stability fix and its lower learning-rate sensitivity are published (Henry et al. 2020, 2010.04245; Dehghani et al. 2023, 2302.05442; Wortsman et al. 2023, 2309.14322). Newer work replaces or changes it (Anson and Aitchison 2025, 2511.21377: learning-rate control of query and key weights; Tao et al. 2026, 2611.10560: QK-MAP beats QK-norm and plain attention at 190M-7B parameters; Kimi Team 2025, 2507.20534: QK-clip under Muon). The step-count crossover at the best learning rate is not reported in any of them.
