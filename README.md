# Arithmetic reasoning with GRPO

Hangyi Gan · NYU Deep Learning · Fall 2026 · Project 2

[Paper](report/Arithmetic_GRPO.pdf) · [LaTeX](report/Arithmetic_GRPO.tex) · [Executed analysis](analysis.ipynb) · [Validation results](results/validation.csv) · [Submitted CSV](submission.csv)

The evaluation uses a frozen Qwen2.5-0.5B-Instruct backbone, one LoRA adapter, a fixed six-example prompt, one greedy completion per question and the course parser.

| Checkpoint | Trainable parameters | Easy | Medium | Hard | Overall |
|---|---:|---:|---:|---:|---:|
| Frozen, course template | 0 | 95 | 41 | 3 | 139/300 |
| Starter GRPO | 540,672 | 96 | 43 | 2 | 141/300 |
| Frozen, six examples | 0 | 99 | 100 | 95 | 294/300 |
| EXP077_arm1_42, validation leader | 540,672 | 100 | 100 | 97 | 297/300 |
| EXP089_short14, submission | 946,176 | 99 | 100 | 96 | 295/300 |

Kaggle scored the submitted rank-14 file **0.97222 public** and **0.97857 private**. The rank-8 checkpoint is its parent. The reported leaderboard scores belong only to rank 14.

## Start here

Open [analysis.ipynb](analysis.ipynb) to inspect executed CPU summaries and paired-seed plots. The notebook reads the recorded counts and checks their internal consistency. For a fresh validation run, follow the GPU commands below. The course data are distributed separately. Put the original files in `data/train.csv`, `data/validation.csv` and `data/test.csv` without resaving them. Keep the original line endings. No training command reads test data.

Use Python 3.12 on a single BF16-capable NVIDIA GPU with CUDA PyTorch preinstalled. The experiments used an A100 40 GB for the final comparison and a T4 for the starter baseline. Install the pinned training stack in a clean environment and restart the kernel if using Colab.

```bash
python -m pip install -r requirements.txt
python model/reward.py
python evaluate.py --csv-only
python check_credit.py
```

The first two checks use only the Python standard library. The third tests padding, ties, total signed advantage, dynamic weights and the gradient through a single TRL 0.18.1 loss call on CPU.

## Submitted checkpoint and inference

The original rank-14 adapter and its manifest are not yet included in this checkout. The following commands require the exported Model directory. Set `--model` to its path or copy its contents into `model/`. Preserve the supplied files byte for byte.

```text
model/
  adapter/adapter_config.json
  adapter/adapter_model.safetensors
  model.json
  inference.py
  prompt.json
  reward.py
```

```bash
python verify.py --model model
python evaluate.py --model model --validation data/validation.csv --output runs/check/validation.csv
python model/inference.py --input data/test.csv --output runs/check/submission.csv
```

Choose a fresh output path for each run. The decoder writes raw text next to each prediction file. The grader checks order and recomputes predictions with the course parser before printing overall, difficulty and expression-family counts. The test command generates answers only. The submission in this repository is the original file. Decoding and adapter hashes can change across runtimes and retraining runs.

| Artifact | SHA-256 |
|---|---|
| Submitted CSV | `ddca14b7d0fb943c09c7f72a8bdb3a91690df0a1cdaff8d91b25ebf77006312e` |
| Rank 14 weights | `6b1c71eaa1c8122e025dfaf2991a5a6a2bf0eae5215ad5087d680cea69bc7c54` |
| Rank 8 parent weights | `87fde0924454340b4b5eadc733665a48ae926db7339d5f2882da224db74a5a48` |

## Training and evaluation

[recipes.json](recipes.json) records the learning rates, schedules, base revision, temperature, rank and credit mixtures. [train.py](train.py) consolidates training into a single-device script. It logs the selected training IDs, per-group rewards, history, trainable count and elapsed time, then exports a decoder alongside each new adapter. [credit.py](credit.py) implements the single-update gradient correction described in the paper. All runs below use the same prompt.

```bash
python train.py parent --seed 42 --out runs/parent
python evaluate.py --model runs/parent --output runs/parent/validation.csv
python train.py short14 --seed 42 --parent runs/parent --out runs/short14
python evaluate.py --model runs/short14 --output runs/short14/validation.csv
```

The parent makes one pass through 1,800 training questions in 900 updates. Rank expansion copies the eight existing dimensions, initializes six additional columns of B to zero and keeps alpha/rank at two. A fresh optimizer trains all 14 dimensions on 70 questions over 35 updates. The original schedule used 41 multiply–subtract questions in the first 70 draws of a 150-question mined stream. The short run uses its own linear decay.

The training code is a reconstruction from the recorded protocol. To replay a saved stream exactly, supply `--order path/to/planned_order.json` containing a JSON array of training IDs. Without a saved order, the continuation mines the new parent's outcomes and breaks ties with a seeded shuffle. The chosen questions can differ from the archived stream. The submitted CSV must be verified with the original adapter.

### Ablations

The examples below assume the parent is in `runs/parent`. Each continuation starts independently from those weights. The paired credit and supervision comparisons used seeds 2026, 42 and 17. The digit-bonus factorial comparison used seed 2026. The SFT control implements the answer mask and one-epoch schedule as a standalone rerun.

```bash
python controls.py frozen --out runs/frozen
for seed in 2026 42 17; do
  python train.py focused60 --seed "$seed" --out "runs/focused_$seed"
  python train.py uniform --seed "$seed" --out "runs/uniform_$seed"
  python train.py parent --seed "$seed" --out "runs/prefix_$seed"
  python controls.py line --seed "$seed" --out "runs/sft_$seed"
  python train.py uniform --seed "$seed" --parent "runs/sft_$seed" --out "runs/warm_$seed"
done
python controls.py digits --seed 2026 --out runs/sft_digits
python train.py uniform --seed 2026 --parent runs/sft_digits --out runs/warm_digits
python train.py uniform --digits --seed 2026 --out runs/digit_uniform
python train.py parent --digits --seed 2026 --out runs/digit_prefix
for arm in prefix09 prefix27; do
  python train.py "$arm" --seed 42 --out "runs/$arm"
done
for arm in focus mined dynamic continue8 expand14; do
  python train.py "$arm" --seed 42 --parent runs/parent --out "runs/$arm"
done
```

Use `python evaluate.py --model runs/NAME --output runs/NAME/validation.csv` for each GRPO run. The control script evaluates its own outputs. For the supplied baseline, use the original course starter kit in its own directory with its bundled dependencies.

```bash
python baseline.py predict --data validation.csv --output frozen.csv
python baseline.py train --data train.csv --output starter --steps 150 --rank 8 --lr 2e-5 --seed 42
python baseline.py predict --data validation.csv --adapter starter/adapter --output baseline.csv
```

### Reading the evidence

- [Validation results](results/validation.csv) give counts on the same 300 questions. Empty fields indicate unavailable breakdowns. Early development screens used training-derived holdouts and are discussed separately in the paper.
- [Matched controls](results/controls.csv) compare training coverage, SFT and credit assignment. [Reward controls](results/rewards.csv) separate new ties broken by reward shaping from differences in the sampled strings.
- The rank-8 run had the highest validation count at seed 42. Across three seeds, conventional and prefix-weighted GRPO both averaged 295/300. The paired comparison with the same demonstrations gives a smaller gain than comparison against the supplied baseline.

## Credits

The course supplied the data, starter code and [answer parser](model/reward.py). This project builds on [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [LoRA](https://arxiv.org/abs/2106.09685), [DeepSeekMath](https://arxiv.org/abs/2402.03300), [TRL](https://github.com/huggingface/trl/tree/v0.18.1), [PEFT](https://github.com/huggingface/peft/tree/v0.15.2) and [Transformers](https://github.com/huggingface/transformers/tree/v4.52.4). OpenAI Codex assisted with experiment design, implementation, Colab execution, analysis and report preparation. The model produced the submitted predictions.

