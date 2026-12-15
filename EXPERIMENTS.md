# Reproducing the report

Use the [environment and data instructions](README.md#start-here) first. All paths below are relative to the repository root. The commands in the training sections launch GPU jobs. Each job needs a fresh output directory. To inspect a plan without allocating a GPU, append `--plan-only` to an `early.py` command. Use the published adapters to check validation without retraining.

## Evidence by table

| Report | Procedure | Available evidence |
|---|---|---|
| Table 1 | Course baselines below, then `uniform`, `parent` and `short14` | [Validation counts](results/validation.csv), [A100 and replay predictions](results/validation_predictions.csv) |
| Table 2 | Frozen `four`, `grouped`, `final` | [Prompt files](prompts), [final template](model/prompt.json), Phase IV and V rows of the validation table |
| Table 3 | `focused60`, `uniform`, `controls.py line` and warm-started `uniform` | [Paired seed results](results/controls.csv) |
| Table 4 | `uniform` and `parent`, each with and without `--digits`, seed 2026 | [Reward comparison](results/rewards.csv), [rescoring audit](results/audit.csv) |
| Table 5 | Same order per seed for `uniform` and `parent`. Also `prefix09` and `prefix27` at seed 42 | [Paired seed results](results/controls.csv), [validation counts](results/validation.csv) |
| Table 6 | `focus`, `mined`, `dynamic`, each starting from the same parent | Phase IX records in the validation table and [selection code](train.py) |
| Table 7 | `parent`, then independent `continue8`, `expand14` and `short14` runs | [Configs and summary statistics](results), [training orders](orders), [training history](results/history) |
| Figure 1 | Average consecutive rollout groups within each stage | [Plot data](results/training.csv), [executed analysis](analysis.ipynb), [five-step cross-check](training_history.ipynb) |
| Table 8 | Compare the two archived adapters on the same validation IDs | [Paired integer predictions](results/validation_predictions.csv) and the raw generations written by [the evaluator](evaluate.py) on replay |

The early counts are historical results. The portable launcher reconstructs the methods from the Colab sources. There is no newly trained replication behind these numbers. The two final checkpoints have original weights, group counts and validation predictions. The independent GPU replay is reported separately. Small changes in numerical precision can change a greedy answer.

## Read-only verification

```bash
python check_console.py
python check_early.py --data data
python early.py coverage120 --plan-only
python early.py repeat60 --plan-only
python audit_results.py --data data
python check_credit.py
python verify.py --model model
```

The early check validates the fixed examples against training labels, the train-derived splits, recipe sizes and paired sampling logic. It uses in-memory test counters to exercise the two difficulty buckets. They never enter training, validation or any reported result. The archive audit uses recorded predictions and group counts. The credit test checks gradients on CPU without an optimizer step.

## Course baseline and supervised warm start

```bash
python early.py course_frozen
python early.py course_grpo
python early.py course_sft
python early.py course_warm --initial runs/early/course_sft_42
```

The [original notebook extract](notebooks/archive/NYU_Project2_GRPO.ipynb) includes the Colab calls, the two-epoch training loop and the patch loading the SFT adapter into the course trainer. Its saved source had no executed outputs. The notebook needs the course starter files. The portable launcher uses the project environment. Both use seed 42. The [original warmup code](historical/warmup.py) is for inspection and executes on import in the starter environment.

The T4 baseline used 150 GRPO updates, learning rate 2e-5, four draws, a microbatch of two and four accumulation steps. SFT used a constant 1e-4 AdamW rate, batch 16 and the final line plus EOS as targets. The warm start loads those trainable factors before 150 GRPO updates. Validation used batches of 32 and at most 64 new tokens. The recorded correct counts were 139, 141, 169 and 174 in command order.

## Prompt and coverage controls

```bash
python early.py four
python early.py grouped
python early.py final
python early.py four_grpo
python early.py grouped_grpo --seed 2026
python early.py coverage120
python early.py repeat60
```

The frozen A100 comparison uses one greedy answer per row, batches of 48 and a 96-token cap. The four-example template scored 277/300. Adding two worked products gave 290. Reordering the subtraction example and separating the product calculation gave 294. These last two changes occurred together. The earlier T4 four-example run used a 64-token budget. The two GRPO controls correspond to EXP010 and EXP042.

For the Phase V development comparison, split seed 531028 separates 240 development and 120 reserved questions after exclusions. Seed 2026 selects two blocks of 60 with 42 multiply–subtract items per block. The first block is shared. One run draws another 60 distinct IDs. The other reshuffles the first 60. Both use 60 updates, eight completions per prompt and an initial rate of 1e-5. Historical scores were 235/240 and 236/240. The official-validation comparison in Table 3 uses a different training budget.

## Group size and adapter placement

```bash
python early.py mine
for seed in 42 17 2026; do
  for arm in placement_qv placement_all g4 g8 g8_validation; do
    python early.py "$arm" --seed "$seed"
  done
done
```

Split seed 151026 reserves 100 multiply–subtract items and 40 per other family from the training CSV. The partition keeps reversed factor pairs together. Mining draws eight samples on each of 200 fitting questions with the frozen four-example policy. Each batch of ten uses seed 1818 plus its starting offset. The parent directory for these early runs is `runs/early/`.

The original per-question mining file is unavailable. Use the same regenerated `mine_42/rates.json` for every arm, or pass the original `--rates path/to/fit_difficulty.csv` if available. The counts affect which IDs are selected, so the historical sample order and scores cannot be guaranteed. Only the training split is sampled. All development and validation measurements use one greedy completion.

* Placement uses 120 prompts in 30 updates with groups of four. Query/value rank 8 and all four projections at rank 4 each use 540,672 parameters. Target counts were 51, 52, 52 versus 55, 52, 51 out of 100 in the seed order above.
* The group-size arms use the same 60 prompt draws over 30 updates. Four samples produce 240 completions and eight produce 480. The historical target means were 52.33% and 53.67%. The validation variant samples its 60 prompts from the full training pool and scores on the official 300 instead of the development set.

## Final training and source records

The [complete transcripts](training_transcripts.ipynb) cover four development screens, five full training runs and the short continuation. Each output cell displays a saved training process followed by its evaluation process. The [console directory](results/console) contains both original logs for each run with standardized filenames and unchanged contents. The [manifest](results/console/manifest.json) records SHA-256 digests and the largest observed difference between a logged reward and the mean reward recomputed from the corresponding 80 training completions.

The source audit compared 979 logging intervals with 78,320 parsed training samples. The largest absolute difference was below 2.4e-8. Evaluation counts were checked against 960 development predictions, 480 reserved predictions and 1,800 official validation predictions. The raw responses were checked against the original course files before publication. The public checker independently verifies the console records against the saved counts. The development logs also print a family-balanced score that can differ from the fraction of questions answered correctly.

The original Colab reviews retain 16 outputs from Phase VIII and five from Phase XI. The early Colab extract has no saved outputs. This transcript collection only covers the two phases for which original training and evaluation logs were available.

The [training commands](README.md#training-and-evaluation) include all three seeds, SFT, the digit reward, credit weights and the continuations. Use [recipes.json](recipes.json) and [credit.py](credit.py) for exact settings. Each continuation starts from the 900-update parent. The submitted run uses its own 35-update decay schedule. The uniform Phase VI control retains its recorded validation score. Its group log was unavailable for verification, so the active count is blank. Table 4 measures tie breaking by comparing scores on the same sampled responses within each digit run.

The [Phase VIII](notebooks/archive/NYU_Phase_VIII_Credit.ipynb) and [Phase XI](notebooks/archive/NYU_Phase_XI_Rank14.ipynb) notebooks are archival reviews with the original figures and printed results. Their optional training calls were disabled. Rerunning those historical reviews requires the original experiment tree in `PROJECT_ARCHIVE`. Private storage references and interactive output metadata were removed. Use [training_history.ipynb](training_history.ipynb) for a standalone CPU review. It reads the original Trainer JSON files, checks the hashes in [provenance.json](results/history/provenance.json) and reconciles 14,960 samples with the logged rewards. The accompanying log files are excerpts from the training processes.
