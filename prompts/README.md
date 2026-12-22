# Reflection guidance

Text added to GEPA's reflection prompt by `src/lab/proposer.py` in the campaign configurations (see `notebooks/06_campaign_arm.py`).

GEPA 0.0.17's default reflection prompt (`gepa/strategies/instruction_proposal.py`) contains this paragraph:

> Read all the assistant responses and the corresponding feedback. Identify all niche and domain specific factual information about the task and include it in the instruction, as a lot of it may not be available to the assistant in the future. The assistant may have utilized a generalizable strategy to solve the task, if so, include that in the instruction as well.

| File | Used in | How |
|---|---|---|
| `reflection_generalisation.md` | Generalization guidance; generalization + length guidance; generalization + memory | Replaces the paragraph above; the rest of the template is unchanged |
| `reflection_compactness.md` | Generalization + length guidance | Added after the generalization paragraph |
| `reflection_memory.md` | Generalization + memory | Header of the research-memory block, inserted before "Your task is to write a new instruction" |

Default GEPA uses the template unchanged. Every campaign run logs the original and the modified template to MLflow.
