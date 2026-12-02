# GitHub account-risk audit

Research artifact for *How Manipulable Are LLM-Based Account-Risk Judgments? Profile Edits, Appended Activity Statistics and Operator Choices*.

The study compares three-class model judgments about the same GitHub accounts under changes to the displayed profile, appended activity statistics, and prompt configuration. The archive contains 13,020 evaluation accounts, including 5,000 in the enriched comparison. All published account keys were generated specifically for this release. The unit of analysis is an account. Model judgments describe the output of a particular workflow.

## Reproduce the main results

Version 1.1.0 matches the tables and figure numbering of the 2 December 2026 manuscript and separate supplementary material. The reviewer guide maps all 15 main tables, 24 supplementary tables and five figures to public inputs, commands and access limits. [Table and figure index](RESULTS_INDEX.md)

Tested with Python 3.12. From the repository root:

```sh
python -m venv .venv
# Activate the environment using your shell, then run:
python -m pip install -r requirements.txt
python reproduce.py --output outputs/results.json
```

Installation requires access to NumPy or a cached wheel. The analysis then runs offline. The command verifies the checksums, reconstructs all recorded account labels from the temperature slots, and writes the transition matrices, flag counts, edit estimates, PCA rankings and paired intervals. Run `python reproduce.py --resample --output outputs/resampled.json` to generate a second set of 10,000 paired bootstrap samples from the public rows.

To also generate the three model columns of Table 8, Tables S10/S22/S23 and the five figures, run:

```sh
python -m pip install -r requirements-figures.txt
python reproduce.py --output outputs/results.json --tables outputs/tables --figures outputs/figures
```

The second-model analysis uses 49,287 successful GLM-5.3 responses across seven conditions. It selects each account’s last successful response at requested temperature 0.3. W has 4,999 selected responses and every other condition has 5,000. On their respective flagged sets, the repeat-adjusted profile, matched and full-bundle releases are 34.05, 19.39 and 51.38 percentage points. The matched-minus-profile difference is −14.66 points (95% interval −17.22 to −12.12). The paired repeat uses 2,404 accounts for W and 1,430 for P, with 1,401 in both repeat subsets. Separate DeepSeek reruns and GLM repeats use different denominators and timing. [Response selection and resampling](data/README.md)

On the 5,000-account frame, 773 of the 1,192 accounts flagged by the profile-only condition receive a Benign label after the edit, compared with 124 on the same-input rerun. The difference is **54.45 percentage points**. For the enriched condition, the counts are 240 and 48 out of 435, a difference of **44.14 points**. Conditioning both comparisons on the same 420 originally flagged accounts reverses their ordering. In the shuffled-value pair, 234 of 432 flagged accounts receive a Benign label after the edit.

## Find a result

| Paper comparison | Input | Result in generated JSON or archived summary |
|---|---|---|
| Original and edited profiles, source count, appended statistics, reruns | `data/model_outputs.csv.gz` | `protocol_transitions` has nine paired matrices, numerators and denominators |
| Net edit effect, protocol-specific and shared flagged populations | Public votes and paired resample counts | `paired_effects.net`, with reported aggregates in [paired_edits.json](reported/paired_edits.json) |
| Own and shuffled behavioural values, vote mass, number of fields changed | Public votes, changed-field count and paired resample counts | `paired_effects.placebo` and [placebo.json](reported/placebo.json) |
| Four other models and changes to demonstrations, system or source count | Public votes and recorded outputs | `model_distributions`, `operator_comparisons` and [model_comparison.json](reported/model_comparison.json) |
| Frozen PCA feature set | Two aggregate correlation matrices | `pca` gives the retained variance and ranked features for each population |
| Structured profile changes and nominal offline units | Public change indicator and unit counts | `structured_profiles_changed` and `nominal_units_quartiles` |
| Field exposure, temperature dispersion and sensitivity exclusions | Aggregate counts and stratified matrices | [Appendix results](reported/appendix.json) |
| Agreement and discrimination against the human reference | Published aggregate results | [Reference summary](reported/reference_summary.json) |
| Supervised comparison using the finalized reference | Published aggregate results | [Supervised summary](reported/supervised_summary.json) |
| GLM-5.3 six-demonstration edit replication, R23–R29 | Public response history, paired rows, historical aggregate resamples | `glm53` and `table_8` |
| Example overlap, donor permutation, field exposure, exclusion sensitivity | Public exclusion counts, random-ID pairs, field-pattern counts and indicators | `design_checks` and `paired_tests` |
| Reference and supervised recalculation | Human-reference histograms, repeat-level pair credits, confusion counts and 200 permutation statistics | `reference_metrics` and `supervised`; [restricted-input replay](supervised/README.md) |

[Data dictionary](data/README.md) · [Prompts and offline edit conditions](protocols/README.md) · [Access and licensing](DATA_AVAILABILITY.md)

## Interpreting the comparisons

The four additional models share one nine-demonstration protocol. DeepSeek uses six demonstrations in the core conditions. A release counts an originally flagged account that a comparison condition labels Benign. Correctness requires separate evidence. Each same-input control is a single archived rerun. The shuffled arm has no same-input rerun of its own. Raw release in that arm is compared with raw release in the corresponding own-value arm.

The three-class task builds on Tania et al., *Who is Creating Malware Repositories on GitHub and Why?*, WWW Companion 2024. [Original study](https://doi.org/10.1145/3589335.3651582)
