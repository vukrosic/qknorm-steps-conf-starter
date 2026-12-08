<!-- starter-top:start -->
# QK-Norm Can Hurt Short Runs but Helps Long Ones

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At each model's best learning rate, at what number of steps does QK-norm start to help, and does that point move with width?

**Result:** With one head and 64-token windows QK-norm raises the best loss by 0.007-0.054 at 100 steps or fewer, flips sign between 71 and 227 steps with no steady width trend, and afterwards helps more the longer and wider the model (up to 0.27 at 800 steps).

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/qknorm-steps-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/qknorm-steps-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/qknorm-steps-conf-starter
cd qknorm-steps-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day on a laptop CPU. Base command (main setting, one head, 512 tokens per step):

```bash
B="python3 testbed/train.py --data data/fineweb_v1024 --layers 2 --seq 64 --batch 8 --eval_tokens 16384 --out runs/new.jsonl"
```

Score every new sweep with `python3 analysis/crossover.py` (it reads `runs/new.jsonl` and prints each gap). Use 3 or more learning rates per arm around the best from Figure 1 and add one more whenever the best sits at the sweep edge.

**What makes multi-head models different?** With 2 heads of size 64 at width 128 QK-norm helps at 25 steps; with 8 heads of size 16 it costs 0.024 at 100 steps. Sweep width 128 at 50 and 100 steps with `--heads 1, 2, 4, 8` (head size 128 to 16) and width 64 with `--heads 1, 2, 4`. Pass bar for a head-size rule: the gap at 100 steps falls with head size in at least 3 of 4 head counts at both widths.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "QK-Norm Can Hurt Short Runs but Helps Long Ones".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter. Question: at each model's best learning rate, after how many training steps does QK-norm start to help, and does that point move with width?

Answer from 1,952 reused and 91 new small-scale runs (2-layer Muon transformers, 41k-7.4M parameters): with one attention head and 64-token windows, QK-norm raises the best loss by 0.007-0.054 in 16 of 17 cells at 100 steps or fewer. The sign flips between 71 and 227 steps, with no steady trend over widths 16-96. After the flip the gain grows with steps and width, up to 0.27 at 800 steps and width 128. With 128-token windows (width 64) short runs are a tie, and models with several heads are mixed (5 of 10 short cells). Longer warmup, z-loss, a fixed output-head learning rate and a width-scaled Muon step do not remove the short-run cost. Closest paper: Wortsman et al. (2023), arXiv:2309.14322.

## What is inside

| Path | What it is |
|---|---|
| PAPER.md, PAPER.pdf | The paper (two-column ICML preprint), built from PAPER.md by the paper build script. |
| testbed | Decoder-only transformer (RMSNorm, RoPE, optional QK-norm, SwiGLU, no biases, untied head), Muon on block matrices and Adam on embeddings, head and norm gains. Each run appends one JSON row. |
| data | FineWeb-Edu token files with a 1,024-token BPE vocabulary (see data/README.md). |
| runs/index_rows | The 1,952 stored runs the analysis uses, taken from the shared run index (same code and data). |
| runs/new | New runs (server CPU): short and long cells that place the flip point, extra learning rates for edge cells, 2 reruns of stored runs. |
| runs/grids | The grids the new runs came from. |
| runs/summary | Analysis output: every gap, flip points, learning-rate curves, baseline scores. |
| analysis/crossover | Builds runs/summary from the stored and new runs. |
| analysis/figures | Figures 1-3. |
| baselines/README.md | The 5 published methods (QK-norm and four stability fixes) and their scores on this question. |
| direction | DIRECTION.md (question, findings, what is not shown), IDEAS.md (open questions with commands), LITERATURE.md (verdict, closest paper). |
| reproduce.sh and its grid | Reruns 12 stored runs (QK-norm on and off at 50 and 200-400 steps) and checks their final losses. |

## Quick start

```bash
pip install -r requirements-train.txt
python3 -I testbed/prepare_data.py --vocab 1024
python3 analysis/crossover.py && python3 analysis/figures.py    # gaps, flip points and figures from stored runs
sh reproduce.sh                                                 # 12 runs, 2-19 s each
python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 1 --seq 64 --batch 8 --steps 50 \
  --lr 0.0207 --qk_norm 1 --eval_tokens 16384 --tag try --out runs/try.jsonl
python3 paper/build_pdf.py "$PWD"                               # PAPER.md -> PAPER.pdf
```

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
