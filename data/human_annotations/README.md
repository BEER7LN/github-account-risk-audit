# Human reference annotations

[annotations.csv](annotations.csv) contains one row for each of 554 reviewed
accounts. The ratings describe judgments about archived evidence. They do
not establish anyone's intent, misconduct or current account status. Avoid
re-identification attempts and use these data only for research on judgments.

| Column | Meaning |
| --- | --- |
| `annotation_id` | Random release-specific token. It has no correspondence to the model table's `study_id`. |
| `first_label` | Initial rating before adjudication, available for all 554 records. |
| `second_label` | Independent second rating for 170 records. A blank means no second rating. |
| `adjudicated_label` | Joint decision for the 48 disagreements. Blank for all other records. |
| `final_label` | Sole rating for 384 records, shared rating for 122 pairs or joint decision for 48 pairs. |

The labels are `Benign`, `Likely Malicious`, `Malicious` and `Unknown`.
The six Unknown pairs are indeterminate. A blank always indicates an
inapplicable field. The two annotators jointly resolved disagreements with
the source of each proposed label and model predictions hidden.

## Check agreement

Run `python data/human_annotations/verify.py` from the repository root.
The script checks the label counts and decision paths, then compares agreement
with [the reported results](../../reported/reference_checks.json).
For the 164 pairs with two determinate ratings, the original ratings agree
in 116 cases. Unweighted Cohen's kappa is 0.540 for three classes and 0.622
when both non-Benign determinate classes are combined. Agreement describes
the selected subset. Adjudication does not enter these calculations.

## Sampling and linkage

The 13,000-account human sampling frame comprised 5,000 enriched and 8,000
other accounts. A random draw without replacement selected 150 from each
pool. Targeted additions contributed 139 and 115, respectively. Second
ratings were selected unevenly. See [allocation by stratum](../reference_allocation.csv)
and [second_rating_coverage](../../reported/reference_checks.json) for group counts.
Pooled label frequencies do not estimate population prevalence.

The rows were shuffled and assigned fresh random IDs. No account identifiers,
row-level sampling groups, evidence text, timestamps, model predictions or
crosswalk are included. Do not join tables by row order. A distinctive rating
pattern may still be recognizable to someone with prior knowledge. These
records support annotation checks. Reconstructing the evidence or pairing
human ratings with predictions requires separate restricted material.
