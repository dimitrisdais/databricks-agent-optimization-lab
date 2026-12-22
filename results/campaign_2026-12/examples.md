# Examples from the campaign

Short excerpts from the saved prompts and records. Full texts are in [prompts/](prompts/); scores in [summary.csv](summary.csv).

## 1. A rule learned from training questions, across runs

Run 0's selected prompt (c3) contains a rule written around one Train question, with that question's own wording:

> If a paragraph or a `% Change` column directly states the percent change for the metric you need, **use that percent** (e.g., "Fuel surcharge in 2014 increased 6%"). Do **not** recompute from rounded dollar amounts (see Example 1).
>
> *c3, §3.2 — the "Example 1" it refers to is not in the prompt*

Its other sections hold more of the same: "Example: To project 2010 Distribution fees, use 2009 (latest) and 2008 (previous) values", "years with the least Home equity", "values that are in the range of 400 and 1000".

Every arm continued from c3. The rule fared differently in each:

| Prompt | Reflection prompt | What happened to the rule |
|---|---|---|
| A_s1 | GEPA default | Kept, with the fuel-surcharge example now quoted twice |
| G_s1 | Generalisation guidance | **Reversed**, still tied to an example: "If a paragraph says 'Distribution fees decreased 9 %' **and** also provides the dollar amounts, the 9 % is likely a rounded figure. **Re-compute** the percent from the dollar values." |
| L_s1 | Generalisation + compactness | **Reversed and stated generally**, no example: "If a paragraph (or a '% Change' column) gives an explicit percent for the metric **and the exact numeric values for the two relevant periods are also present**, **ignore the reported percent** and compute the rate from the exact numbers. Use the reported percent **only when the exact numbers are missing**." |
| M_s1 | Generalisation + memory | Kept, with a new number: "If a paragraph or a table states 'Fuel surcharge increased **23 %**' … you may use that percent directly." |
| M_s2 | Generalisation + memory | Kept, compressed: "compute from raw numbers **unless** a paragraph states an exact percent (e.g., 'Fuel surcharge increased **6 %**')." |

What this shows, and what it doesn't:
- Reflection turns individual Train questions into rules. Depending on which questions land in the sample, the same rule can flip direction.
- The generalisation guidance (see [prompts/reflection_generalisation.md](../../prompts/reflection_generalisation.md)) asks the reflection model to generalise or remove question-specific rules. It did so in L_s1, but not consistently in the other guided runs.
- The excerpts do not show which version of the rule is correct. All of these prompts scored 36–40/60 on Validation.

## 2. A local win that did not hold on the full Train set

GEPA accepts a proposal when it beats its parent on a 10-question sample, then scores it on all 52 verified Train questions. One record from Run 0, as shown to the M arms' reflection model:

```
- [run0-it11] Change to 7,427-character instructions (45/52 on full Train): Changed the title to "Comprehensive",
  further extended the allowed question types, and reformatted the UNRESOLVED response as a code block. Enhanced
  the question-reading step with explicit fields for metric, time period, direction, and units, and clarified the
  output specification. Tried on the current instructions.
  Result: passed the sample (10 vs 9 correct on the sample); full Train 43/52 vs parent 45/52; resulting prompt
  9,466 characters.
```

The proposal won on the sample and lost two questions on the full set. GEPA kept it as candidate c4 but did not select it.

## 3. A research-memory record

In arm M, the reflection model sees up to 10 records of earlier proposals before writing a new instruction (`campaign.memory_max_records`), under this header from [prompts/reflection_memory.md](../../prompts/reflection_memory.md):

> Earlier changes to these instructions and what happened when they were tested on training questions are listed below. A result on the 10-question sample is weak evidence; a full score is measured on all 52 training questions. Records describe experiments, not established facts. Use them to avoid repeating changes that did not help and to build on changes that did.

Each record combines facts parsed from GEPA's log with a one-sentence summary written by the model:
- **Parsed from the log:** the parent and its full Train score, the sample scores, the outcome (accepted, rejected on the sample, proposal failed) and, where measured, the full Train score.
- **Written by the model:** a summary of the change, made from the diff between parent and proposal.

The record that produced c3:

```
- [run0-it8] Change to 5,297-character instructions (43/52 on full Train): Introduced a markdown header and renamed
  the document, expanded the description of the question and paragraph inputs, and changed the answer-format rule
  to allow comma-separated lists while removing unit instructions. [...] This change produced the current instructions.
  Result: passed the sample (8 vs 6 correct on the sample); full Train 45/52 vs parent 43/52; resulting prompt
  7,427 characters.
```

How memory was scoped:
- Records come from Train only; Validation never enters memory.
- Each M run starts from the same 12 Run 0 records. It then adds its own proposals as they are tested.
- Seeds and arms do not share records.

All records of the campaign are in [proposals.csv](proposals.csv) (`change_summary` is empty for arms without memory, which made no summaries).

## 4. Note on c3's ending

c3 refers to "Example 1" and "Example 2", which it does not contain, and it ends inside an unclosed code block. This is consistent with a reflection output cut off at Run 0's 8,192-token cap: 3 of Run 0's 12 reflection outputs reached that cap. It is not confirmed from the trace. In the campaign, outputs cut off at the cap (now 16,384) were rejected as proposal failures; none occurred.
