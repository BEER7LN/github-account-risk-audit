# GitHub account-risk audit

Companion code and data for *How Manipulable Are LLM-Based Account-Risk Judgments? Profile Edits, Appended Activity Statistics and Operator Choices*.

## Run the audit

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root. After installation the analysis runs offline without an API key.

```sh
python -m pip install -r requirements-figures.txt
python reproduce.py --output outputs/results.json --tables outputs/tables --figures outputs/figures
```

The program verifies `SHA256SUMS`, checks the recorded votes and writes 17 CSV files and seven PDFs. To run the numerical checks alone, install `requirements.txt` and run `python reproduce.py`. Add `--resample` to draw 10,000 paired account samples for the edit comparisons. The default intervals use aggregate bootstrap counts in the historical draw order. Fresh draws use the public row order and can give slightly different endpoints.

A successful run reports 13,020 evaluation accounts and 5,000 enriched accounts. On each protocol’s own flagged accounts, DeepSeek’s repeat-adjusted release is 54.45 and 44.14 percentage points. The enriched minus profile-only difference is −10.31 points and becomes +9.29 on the 420 accounts both protocols flagged. The corresponding own-set difference on GLM-5.3 is −14.66 points.

## Find a result

| Paper | Files and output |
|---|---|
| Tables 1–3, S1–S2 and S34 | `protocols/` holds field definitions, system messages, target templates and run metadata. `data/pca_*.json` contains the correlation matrices used to check the feature rankings. |
| Tables 4–5, S3–S18 and S32–S33 | `analysis/` reads the pseudonymized votes, GLM responses, donor pairs and grouping indicators in `data/`. See `table_4.csv`, `table_5.csv`, `table_S3.csv`, `table_S4.csv`, `table_S12.csv`, `table_S14.csv`, `table_S15.csv`, `table_S17.csv`, `table_S32.csv`, `table_S33.csv` and the JSON keys `paired_effects`, `design_checks`, `glm53` and `rerun_baselines`. |
| Tables 6–7 and S19–S27 | See `table_6_vote_ranking.csv`, `table_6_aggregate_label.csv`, `table_7.csv`, `table_S23.csv` through `table_S25.csv`, `table_S27.csv`, `data/reference_allocation.csv` and `reported/*reference*.json`. The CSV files combine calculations from public counts with archived estimates marked `archived_`. |
| Tables S28–S31 | `edits/` contains offline rules, feature calculations and frozen candidate lists. See `design_checks.field_exposure`, `reported/run_inventory.csv` and `reported/early_run_distributions.csv`. R09 has only aggregate evidence. |
| Figures 1–5 and S1–S2 | `analysis/plots/` renders the flagged-set composition, the placebo comparison, the ROC curves, the flagged shares, the flagged share against AUC, the vote strata and the agreement changes from the public results and aggregates. |
| Supervised comparisons | `supervised` in the results JSON summarizes repeat scores and the permutation test. `reported/supervised_summary.json` contains the archived estimates. |

Table 8 summarizes the scope of the comparisons. Tables 1–3 and the inventory tables describe the inputs. The CSVs contain numerical values without typesetting. JSON fields ending in `_pp` use percentage points. In `paired_effects`, 0.01 is one percentage point.

## Read the conditions

`study_id` is a random pairing key. Each five-vote string follows temperature order 0, 0.3, 0.5, 0.7, 1. B, L and M mean Benign, Likely Malicious and Malicious. R02 uses T, L and U for trusted, Likely Malicious and untrusted. A dash marks a missing response. An empty cell means the condition is absent. Plurality ties follow the first tied vote.

| Keys | Recorded inputs |
|---|---|
| W, Wr, C2 | Profile, unchanged rerun and edited profile (W′ and W_J in the paper for Wr and C2) |
| P, Pr, C5, C4 | Enriched profile, unchanged rerun, matched profile edit and joint edit (P′, C₅ and P_J) |
| F, G | Original and edited profile with the same donor’s twelve activity values (P̃ and C̃₅) |
| A1 (S), swapped, demo_count | DeepSeek with the source-list count in target and examples, with two example labels exchanged, or with the count in examples only |
| R05–R08, R10, R11 | Four nine-example model runs, GLM-5.3 with the count in the target only, and that condition without the two target dates |

GLM-5.3 edit comparisons use the last successful response at temperature 0.3. Repeat rates average available other-temperature responses within each eligible flagged account, then average across those accounts. A flag is a model output. A label change does not establish an error or a successful platform action.

## Optional checks

```sh
python -m pip install -r edits/requirements.txt
python -m edits.build --output outputs-example.json
python protocols/field_audit.py protocols/example_pair.json
```

The builder uses `edits/synthetic.json` by default and writes to a new file. Supply `--input FILE` for records in that format. Enriched records also need `top15`, `follow_record`, `states_record` and `activity_record`. Add `donor_top15` for F and G. `protocols/historical_sources.json` identifies the source files used for the packaged functions. `SHA256SUMS` covers the distributed files.

Public datasets are stored in `data/`; human-reference aggregates are in `reported/reference_summary.json`, `reported/reference_checks.json`, `reported/placebo_reference.json` and `reported/glm53_reference.json`. `data/reference_allocation.csv` contains group counts, without individual human labels. Collection, annotation and request timestamps are omitted from the released datasets and run metadata. The field definitions retain account creation and update dates because they are experimental inputs. Dates in `edits/synthetic.json` are fictional example values.

[Human reference annotations](data/human_annotations/) include 554 shuffled records with release-specific random IDs. Run `python data/human_annotations/verify.py` to check initial ratings, second ratings, adjudications and final labels against the reported agreement statistics. Row order and IDs do not link these ratings to model outputs.

The public data omit account identities, original profile and demonstration content, raw service records, a crosswalk between human ratings and model outputs, and training vectors. Public counts support single-condition AUC and agreement calculations. Historical inference, original-input reconstruction, paired human-reference intervals and model fitting require additional restricted records.

With authorized access to the corresponding study package, run `python -m edits.replay --package PATH`, `python reference/calculate.py --package PATH` or `python reference/checks.py --package PATH`. In a separate Python 3.12 environment install `supervised/requirements.txt` and run `python supervised/train.py --package PATH` to check inputs. Add `--output NEW_PRIVATE_DIRECTORY` to fit the models and save private predictions.

The [MIT license](LICENSE) covers the software. Third-party inputs retain their own terms.
