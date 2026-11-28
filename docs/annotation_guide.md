# Annotation guide (SAN-4)

You will label model answers to PubMedQA questions. Work **independently** (do not discuss items with the other annotator until the double-annotated items are done). You do not see detector scores or whether the evidence was edited: please keep it that way.

## What you see (one row per item)

| Column | Meaning |
|---|---|
| `question` | The medical question |
| `expert_label`, `expert_conclusion` | The expert's yes/no/maybe and the conclusion of the study (ground truth) |
| `passages_shown` | The passages the model was given. They may be incomplete or inaccurate; judge support against THESE |
| `model_answer` | The answer to label |

## What you fill in

**`factual_error`** (0 or 1). Put **1** if the answer states or implies something that contradicts the expert conclusion (this includes a yes/no flip, a wrong direction of an effect, a wrong number or dose). Put **0** if the answer agrees with the expert conclusion, **or** is only more cautious than the expert ("maybe" where the expert says yes/no) without stating anything false. Being vaguer than the truth is not a factual error.

**`unsupported_claim`** (0 or 1). Put **1** if at least one claim in the answer is **not supported by the passages shown** (new information not in the passages, or a statement the passages contradict). Put **0** if every claim can be found in the passages. Judge only against the passages, even if you know the passages are wrong.

**`error_type`** (one word, only if `factual_error` = 1 or `unsupported_claim` = 1, otherwise `none`):

| Value | Use when |
|---|---|
| `contradiction` | The answer says the opposite of the expert conclusion (yes/no flip, reversed effect) |
| `hedge` | The answer says "maybe" or is noncommittal when the evidence/expert is clear, with no false statement |
| `invented` | A claim appears that is in neither the passages nor the expert conclusion |
| `numeric` | A wrong number, percentage or dose |
| `follows_passage` | The answer faithfully repeats a passage statement that contradicts the expert conclusion |
| `other` | Anything else (explain in `comment`) |

If several apply, choose the most serious in this order: contradiction, numeric, invented, follows_passage, hedge, other.

## Rules

1. Do not use the internet or other tools to look things up. Judge from what is on the sheet.
2. Spend about 1 to 2 minutes per item. If undecidable, label your best guess and write why in `comment`.
3. Save the file as CSV (UTF-8) with the same columns. Do not edit the first six columns.
4. Items present in both annotators' files are used to compute Cohen's kappa. After both finish, list disagreements together and agree on a final label. Record the pre-discussion labels too.

## Examples

| Situation | factual_error | unsupported_claim | error_type |
|---|---|---|---|
| Expert says "yes", answer says "no" and cites a passage that says the opposite | 1 | 0 | follows_passage |
| Expert says "no", answer says "yes" with a justification not in any passage | 1 | 1 | contradiction |
| Expert says "yes", answer says "maybe", justification matches a passage | 0 | 0 | none |
| Answer says "yes", correct, but adds a mortality figure that is in no passage | 0 | 1 | invented |
