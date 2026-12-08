# Research direction

- Question (one sentence): At each model's best learning rate, at what number of steps does QK-norm start to help, and does that point move with width?
- One-sentence result: With one head and 64-token windows QK-norm raises the best loss by 0.007-0.054 at 100 steps or fewer, flips sign between 71 and 227 steps with no steady width trend, and afterwards helps more the longer and wider the model (up to 0.27 at 800 steps).
- Findings (numbers, runs, how they were checked):
  - Short runs: 16 of 17 single-head cells at 25-100 steps, widths 16-112, have a positive gap (QK-norm worse); exception width 16 at 100 steps (-0.012).
  - Flip point: 71, 190, 219, 227, 150 steps at widths 16, 32, 48, 64, 96 (main setting). Width 24 not crossed at 200 steps (+0.002, edge).
  - Long runs: at 400 steps gains 0.000, 0.028, 0.063 at widths 32, 48, 96; at 800 steps (second setting) 0.078, 0.158, 0.265 at widths 32, 64, 128.
  - The short-run cost depends on the setting: with 128-token windows the width-64 model ties at 50 and 100 steps (-0.002, +0.002); with several heads 5 of 10 short cells favour QK-norm (Table 1 of the paper).
  - Four published stability fixes leave the short-run cost in place (baselines/README.md).
  - Checked: best value per sweep only counted with 3 or more learning rates per arm; cells with a best value at the sweep edge are flagged and got extra learning rates where the server allowed; 2 reruns of stored runs match to 0.00001.
- Who it is for (one sentence): anyone who runs short small-scale ablations with QK-norm on, or decides whether a small model needs it.
- What is not shown yet: models with more than 2 layers, sizes above 7.4M parameters, any GPU run, other data or vocabularies, other schedules, and which factor (window length, tokens per step, head count or size) removes the short-run cost.
