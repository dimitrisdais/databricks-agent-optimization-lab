# Instructions for coding agents

Databricks Agent Optimization Lab: DSPy/GEPA prompt optimization of a financial reasoning solver, deployed as a Declarative Automation Bundle on Databricks (Free Edition). Read [README.md](README.md) for the purpose, [docs/SETUP.md](docs/SETUP.md) for commands and [docs/WORKFLOW.md](docs/WORKFLOW.md) for how the code fits together.

## Layout

- `notebooks/` Databricks source-format notebooks, numbered in run order; job definitions in `resources/*.job.yml`.
- `src/lab/` code shared by notebooks and tests; notebooks add `src` to `sys.path`.
- `config/lab.yml` shared settings; `config/lab.local.yml` personal overrides (gitignored, deep-merged by `load_config`). Never put workspace-specific ids, emails or paths in committed files; put them in `lab.local.yml`.
- `prompts/` reflection guidance texts; `results/` an exported, published campaign (do not regenerate or edit without being asked).

## Working rules

- Sync is one-way, local → workspace (`databricks bundle deploy` / `sync`). Edit locally only.
- Use the Databricks CLI profile in `databricks.yml`; never print or commit tokens.
- `databricks bundle validate` (dev and `-t test`) after changing bundle or job YAML.
- Do not start `optimise` or `campaign` runs without asking: they take hours and use the workspace's model quota. Use the `test` target and `--only` for checks.
- Stay within Free Edition: no warehouses, serving endpoints, vector search or other paid resources.
- Do not upgrade pinned packages (`requirements.txt`) without agreement; `src/lab/proposer.py` depends on GEPA 0.0.17's exact reflection template.
- Validation questions must never feed optimization, candidate selection or research memory.
- Keep the scorer (`scoring.py`, `numerical_match.py`) unchanged; it is ported from the harness lab and shared with its results.

## Tests

No workspace or model calls needed (Python 3.12, `pip install -r requirements.txt pyyaml`):

```bash
python tests/test_scoring.py && python tests/test_dataset.py && python tests/test_campaign.py \
  && python tests/test_prompt_registry.py && python tests/test_config_start.py
```

## Databricks tooling

If the Databricks AI tools are installed (`databricks aitools install`), read the `databricks-core` skill before working with the CLI, profiles or bundle deployment.
