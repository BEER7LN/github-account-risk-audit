# Data dictionary

## Account outcomes

`model_outputs.csv.gz` is a UTF-8 CSV, gzip-compressed. One row represents one evaluation account. The six demonstrations in the core protocol are excluded. Each published ID is a random 16-character hexadecimal value, and rows are sorted by that value. The 5,000 enriched accounts are identifiable by a populated P condition. Five temperatures contribute to one account judgment.

| Column | Meaning |
|---|---|
| `study_id` | Within-release pairing key |
| `structured_fields_changed` | Binary indicator of at least one structured profile field difference under the profile edit |
| `profile_units` and `bundle_units` | Nominal units assigned by the archived accounting rules for C2 and C4. The latter is populated on the enriched frame. Units describe offline proposals. |
| `placebo_fields_changed` | Count from 0 to 12 of the appended fields that differ between recipient and donor. Empty outside the enriched frame. |
| `<condition>_votes` | Five positions, in temperature order 0, 0.3, 0.5, 0.7, 1. An empty cell means the account has no result for this condition. A dash marks a slot without a usable label. |
| `<condition>_label` | Recorded plurality, checked against the usable votes. In a tie the first tied class encountered in temperature order wins. |

B = Benign, L = Likely Malicious, M = Malicious. R02 uses the historical general-system vocabulary T = trusted, L = Likely Malicious and U = untrusted. The trusted/untrusted strings here are outputs of a prompted run. Each protocol defines a flag as a class other than its first class. [Condition definitions](../protocols/README.md)

The two pilot columns have different coverage. The demonstration-only count comparison uses accounts with five valid votes in both pilots. Model distributions in the analysis use all recorded account pluralities with their own denominators. The full historical nine-demonstration comparison and the six-example DeepSeek comparison differ in prompt construction.

## Resampling and PCA

For the cross-vocabulary R02 to R05 comparison, use `binary_changes` to compare flag status. The literal three-class matrix also records vocabulary changes such as trusted to Benign.

`net_bootstrap.csv.gz` and `placebo_bootstrap.csv.gz` each contain 10,000 sets of aggregate numerators and denominators from paired resampling of the full 5,000-account frame with replacement. The archived analyses drew multinomial account weights with NumPy seeds 20261125 and 20261126, respectively. Each row uses the same resample across all comparisons within that file. Subtract the corresponding rates within each draw, then take percentiles 2.5 and 97.5. The columns and their construction appear in [paired.py](../analysis/paired.py).

The default command computes point estimates from the public observations and exact historical intervals for the comparisons it reports from the archived resample counts. The optional fresh resampling command applies the same estimator to the randomized public order. Its interval endpoints can vary slightly through Monte Carlo sampling.

`pca_ab.json` and `pca_abc.json` contain the cohort size, ordered feature names and aggregate standardized covariance matrix. A constant feature has zero covariance. The analysis ranks features by squared loadings weighted by variance ratios across five retained components. The AB calculation freezes the enriched 15-feature schema, with three shared counts and twelve additions. ABC summarizes a separate covariance analysis. Row-level feature vectors and social links are withheld.
