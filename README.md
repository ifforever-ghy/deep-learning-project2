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

[Complete training and evaluation transcripts](training_transcripts.ipynb) include all 979 five-step records for ten A100 runs from Phases VIII and XI. The notebook reads the [original console logs](results/console) on CPU. The saved Colab notebooks and this later offline replay are listed separately below. Run `python check_console.py` to check all 20 logs and the two published adapter hashes with the Python standard library.

For a table-by-table guide, see [Experiments and evidence](EXPERIMENTS.md). The [training history notebook](training_history.ipynb) checks all 187 logging intervals against the original sampled group counts and plots reward, loss, gradient norm and learning rate. It runs on CPU without course files or model downloads.

The [early training notebook](notebooks/archive/NYU_Project2_GRPO.ipynb) preserves the original Colab warm-start cells without saved outputs. The [Phase VIII](notebooks/archive/NYU_Phase_VIII_Credit.ipynb) and [Phase XI](notebooks/archive/NYU_Phase_XI_Rank14.ipynb) notebooks preserve the original executed reviews. Their optional training cells were disabled. For a new run from this repository use the portable commands below and in the experiment guide.

[The executed notebook](analysis.ipynb) verifies the archived training records, plots the paired runs and reward curves, and includes an independent GPU replay. [Submitted weights](model/adapter/adapter_model.safetensors) and [parent weights](parent/adapter/adapter_model.safetensors) are stored directly in Git. No separate download or cloud account is required for either adapter.

The course data are distributed separately. Put the original files in `data/train.csv`, `data/validation.csv` and `data/test.csv` without resaving them. Keep the original line endings. No training command reads test data.

The original Colab environment used Python 3.13.18 and PyTorch 2.14.1+cu130. See [the environment record](results/environment.json). The independent replay used Python 3.12.14 with PyTorch 2.8.0+cu128. Use a single BF16-capable NVIDIA GPU with CUDA PyTorch installed. The experiments used an A100 40 GB for the final comparison and a T4 for the starter baseline. Install the pinned training stack in a clean environment and restart the kernel if using Colab.

```bash
python -m pip install -r requirements.txt
python model/reward.py
python evaluate.py --csv-only
python check_early.py --data data
python check_credit.py
```

The first three checks use only the Python standard library. The last tests padding, ties, total signed advantage, dynamic weights and the gradient through a single TRL 0.18.1 loss call on CPU. None of these checks train a model.

## Submitted checkpoint and inference

The [model directory](model) contains the original export. The adapter, prompt, inference script, parser and pinned dependencies are byte-identical to the files listed in the archived model manifest. The [parent directory](parent) is independently runnable. The public repository excludes the course data, private folder URLs, optimizer states and raw rollout text.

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
python audit_results.py --data data
python evaluate.py --model model --validation data/validation.csv --output runs/check/validation.csv
python evaluate.py --model parent --validation data/validation.csv --output runs/check/parent.csv
python model/inference.py --input data/test.csv --output runs/check/submission.csv
```

Choose a fresh output path for each run. The decoder writes raw text next to each prediction file. The grader checks order and recomputes predictions with the course parser before printing overall, difficulty and expression-family counts. The test command generates answers only. The submission in this repository is the original file. The archived 600 generations were reparsed with the supplied parser. Every parsed integer matched its submission row. The CSV and the competition export have identical SHA-256 hashes.

### Replaying validation on another GPU

| Adapter | Original A100 | RTX 5070 Ti | Identical predictions |
|---|---:|---:|---:|
| Rank 8 | 297/300 | 296/300 | 297/300 |
| Rank 14 | 295/300 | 295/300 | 298/300 |

The original A100 results define the tables in the report. With the same frozen base revision, prompt, BF16 precision, SDPA, batch size 48 and greedy decoder, the local rank-14 replay recovered validation item 0274 and lost 0211. The software stack and GPU changed together. See the [paired predictions](results/validation_predictions.csv) for all 300 items. The main analysis uses the original counts, including the per-difficulty scores.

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

Training uses the [original training ID sequences](orders) for all three full-pass seeds and the 35-step run. The ID files contain no expressions or answers. To repeat the expansion without retraining the parent, use the following commands.

```bash
python train.py short14 --seed 42 --parent parent --out runs/from_archive
python evaluate.py --model runs/from_archive --output runs/from_archive/validation.csv
```

The standard-library audit regenerates the 70 IDs in their exact order from the parent group outcomes. The training entry point consolidates the Colab scripts and uses a fresh optimizer for each continuation. The 35-step endpoint is independently trained with a linear schedule. Retraining can produce different weights on other hardware. For exact checkpoint evaluation use the bundled artifacts.

### Ablations

The continuation examples below use the bundled parent in `parent`. Each continuation starts independently from those weights. The paired credit and supervision comparisons used seeds 2026, 42 and 17. The digit-bonus factorial comparison used seed 2026. The SFT control implements the answer mask and one-epoch schedule as a standalone rerun.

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
  python train.py "$arm" --seed 42 --parent parent --out "runs/$arm"
done
```

Use `python evaluate.py --model runs/NAME --output runs/NAME/validation.csv` for each GRPO run. The control script evaluates its own outputs. For the supplied baseline, use the original course starter kit in its own directory with its bundled dependencies.

```bash
python baseline.py predict --data validation.csv --output frozen.csv --batch 32
python baseline.py train --data train.csv --output starter --steps 150 --rank 8 --lr 2e-5 --seed 42
python baseline.py predict --data validation.csv --adapter starter/adapter --output baseline.csv --batch 32
```

### Reading the evidence

- [Group records](results/groups.csv) contain all 1,870 training groups from the submitted lineage. [Training blocks](results/training.csv) reproduce Figure 1. [The audit table](results/audit.csv) covers four training-only screens, five full Phase VIII runs and the short continuation. The first four rows use the development split. The remaining six use validation.
- The original inventory checks covered 573 files in Phase VIII and 61 in Phase XI. The independent log audit reparsed 78,320 sampled completions and 3,240 evaluation records, including training-derived screen and holdout splits. Summaries for the other phases come from their experiment trackers.

- [Validation results](results/validation.csv) give counts on the same 300 questions. Empty fields indicate unavailable breakdowns. Early development screens used training-derived holdouts and are discussed separately in the paper.
- [Matched controls](results/controls.csv) compare training coverage, SFT and credit assignment. [Reward controls](results/rewards.csv) separate new ties broken by reward shaping from differences in the sampled strings.
- The rank-8 run had the highest validation count at seed 42. Across three seeds, conventional and prefix-weighted GRPO both averaged 295/300. The paired comparison with the same demonstrations gives a smaller gain than comparison against the supplied baseline.

## Credits

The course supplied the data, starter code and [answer parser](model/reward.py). This project builds on [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), [LoRA](https://arxiv.org/abs/2106.09685), [DeepSeekMath](https://arxiv.org/abs/2402.03300), [TRL](https://github.com/huggingface/trl/tree/v0.18.1), [PEFT](https://github.com/huggingface/peft/tree/v0.15.2) and [Transformers](https://github.com/huggingface/transformers/tree/v4.52.4). OpenAI Codex assisted with experiment design, implementation, Colab execution, analysis and report preparation. The model produced the submitted predictions.

