# Campaign results, December 2026

The evidence behind the README findings, exported from the original workspace's MLflow experiment and Prompt Registry with [scripts/export_results.py](../../scripts/export_results.py). The export reads saved artifacts only: no model calls and no new scoring. You can inspect the results here without access to that workspace and without repeating the 7.5-hour campaign.

**Setup.** The files use the short labels of the code and MLflow; the [README's Terms](../../README.md#terms) map them to the descriptive names.
- **Run 0:** one default GEPA run (`optimise` job) from the starting prompt c0. GEPA selected c3.
- **Campaign:** six GEPA continuations from c3, the arms A_s1, G_s1, L_s1, M_s1, G_s2 and M_s2 (arm and seed). They ran in one unattended job, 2026-12-21 22:55 to 2026-12-22 06:24 UTC.
- **Evaluation:** c0, c3 and each arm's selected prompt were then run once on all 60 Validation questions.

**Model and settings.**
- Solver and reflection model: `databricks-gpt-oss-120b`, temperature 0.
- GEPA budget: 500 metric calls per run, reflection minibatch of 10.
- Package versions and the other settings are in [run_manifest.json](run_manifest.json).

## Files

| File | Content |
|---|---|
| [summary.csv](summary.csv) | The 8 prompts compared on Validation: Train and Validation scores, Validation by review status, fixed/broken questions vs c0 and c3, length, registry version |
| [candidates.csv](candidates.csv) | Every fully evaluated candidate of Run 0 and of each arm (38 rows; c3 appears again as each arm's c0) |
| [proposals.csv](proposals.csv) | Every reflection proposal (80): sample scores, outcome, full Train score if accepted, change summary (memory runs only) |
| [prompts/](prompts/) | Full text of the 8 compared prompts (`c0.txt` … `M_s2.txt`) |
| [run_manifest.json](run_manifest.json) | Dataset revision and hashes, endpoints, package versions, settings, seeds; per run: times, metric calls, model calls, tokens, rate-limit retries, failed calls |
| [examples.md](examples.md) | A question-specific rule across runs, a local win that did not hold, a research-memory record |

## How to read the numbers

**Train and Validation scores**
- **Denominators.** `train_n` and `val_n` are 60: all questions in the split. Train has 52 verified questions and 8 open or mechanical-only. Validation has 54 verified, 3 open and 3 mechanical-only. The review statuses are explained in the [dataset card](https://huggingface.co/datasets/dimitrisdais/multihiertt-reviewed-subset).
- **`gepa_verified_correct` (out of 52; `candidates.csv`, `proposals.csv`).** GEPA's own score on the verified Train questions. GEPA uses it to accept and select candidates.
- **`train_verified_correct` (out of 52; `summary.csv`).** The verified-question part of `train_correct`.
- **`train_correct` (out of 60).** One run on all Train questions:
  - for c0 and c3, from Run 0's Train table;
  - for arm prompts, from that arm's own Train table.
- **`val_*`.** One fresh run per prompt on all Validation questions, after optimisation. Validation never fed optimisation, selection or memory. It was, however, used in the earlier [harness lab](https://github.com/dimitrisdais/financial-agent-harness-lab), so it is not pristine unseen data.

**Run-to-run variation.** The same prompt scores differently in different runs. c3 scored 50/60 on Train in Run 0, but 42–46/60 when each arm re-scored it as its starting candidate (`candidates.csv`, rows with `sha256_12` 4a7cdc5fbe4f). Differences of a few questions between prompts are within this variation.

**Fixed/broken.** Counted on the 54 verified Validation questions. A question is fixed if the prompt answers it correctly and c0 (or c3) did not, and broken in the opposite case.

**Identifiers.** `sha256_12` is the first 12 characters of the prompt's SHA-256. `registry_version` and `registry_aliases` refer to the Prompt Registry of the original workspace (`workspace.financial_agent_lab.mh_solver`). They are historical references; in your workspace the numbering starts again from your own runs.

**Not included:** raw source contexts, per-question answers, full reflection traces, rejected proposal texts and complete MLflow/Delta exports.

## Regenerate for your own campaign

```bash
pip install "mlflow-skinny[databricks]==3.19.0" pyyaml
DATABRICKS_CONFIG_PROFILE=<profile> python scripts/export_results.py --experiment-id <experiment id> --campaign-id <campaign job run id> --out results/<name>
```

`examples.md` and this README were written by hand. The other files come from the script.
