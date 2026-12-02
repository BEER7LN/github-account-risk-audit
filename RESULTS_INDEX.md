# Reviewer guide to the paper and supplementary material

Table and figure numbers follow the 2 December 2026 manuscript. W, C2, P, C4, C5, F and G denote input conditions within a model. R07 and R10 use nine demonstrations. R23–R29 use six. A change in the output is counted on the intersection of the eligible accounts for that comparison.

Run `python reproduce.py --output outputs/results.json --tables outputs/tables --figures outputs/figures` after installing `requirements-figures.txt`. The names below identify keys in that JSON, filenames in the checkout, or files created under the output directory. “Summary” identifies released group-level evidence. “Restricted” identifies a calculation requiring the original inputs. Independent historical model inference requires the original prompts, profiles and serving configuration.

## Main tables

| Table | Comparison and population | Public result or procedure | What can be checked |
|---|---|---|---|
| 1 | Protocol components changed across paired comparisons | [Protocol definitions](protocols/README.md), five prompt templates | Systems, target schemas, example-label order and recorded conditions. Example text and service-side state are restricted. |
| 2 | Profile and enriched conditions, 13,020 and 5,000 accounts | Protocol definitions, `model_distributions`, `glm53.distributions` | Paired coverage and recorded labels. |
| 3 | Nine DeepSeek comparisons, 13,020 or 5,000 paired accounts | `protocol_transitions` | Recompute changed counts, directions and transition matrices. |
| 4 | Full edits on each protocol’s flagged accounts within 5,000 | `design_checks.vote_stratified`, `design_checks.sensitivity.all`, `nominal_units_quartiles` | Recompute vote strata, any change, release and nominal units. |
| 5 | All 5,000, own flags, 420 shared flags | `design_checks.sensitivity.all` | Numerator and denominator for each endpoint. |
| 6 | Matched edit minus same-input rerun on own and shared flagged sets | `paired_effects.net` | Recompute paired effects and confidence intervals. |
| 7 | Own vs shuffled values in 5,000 accounts | `paired_effects.placebo`, `design_checks.placebo_construction` | Match pairs, inspect dose, recompute release and paired differences. |
| 8 | DeepSeek five votes, DeepSeek one vote and GLM‑5.3 one response in the enriched frame | `tables/table_8.csv`, `glm53` | All three columns, including repeats, shared flags, full bundle, flags removed and placebo differences. W has 4,999 GLM judgments. |
| 9 | Discrimination against the finalized random reference, 296 base or 147 enriched-base determinate cases | `reference_metrics.deepseek`, `reported/reference_summary.json` | Recompute operating points and balanced accuracy. Paired reference intervals are archived, with restricted replay available. |
| 10 | Reference validity within the indicated review allocation | `reported/reference_summary.json → final_reference.validity`, `reference/calculate.py` | Three-class matrices, agreement, kappa, macro-F1 and binary counts. |
| 11 | Vote rankings within each random reference frame | `reference_metrics.deepseek`, `final_reference.frames` in the reference summary | Recompute tie-adjusted AUC and ROC from class histograms. Paired AUC intervals require the reference linkage. |
| 12 | Four model configurations on the common 13,020 | `model_distributions`, `operator_comparisons`, `reported/model_comparison.json` | Vote coverage, class counts, agreement summaries and protocol contrasts. |
| 13 | Reference-risk and reference-Benign flagging by condition and frame | `reported/reference_summary.json → final_reference.validity / multi_model / placebo` | Reconstruct shares from class-stratified counts. |
| 14 | Originally flagged reference-risk accounts by pair and allocation | `reported/reference_summary.json → final_reference.release` | Recompute raw release from counts. Weighted estimates and their uncertainty are archived. |
| 15 | Scope of claims across experiments | Tables 3–14 and the figure entries below | Interpretation depends on the stated account population, edit condition, reference subset and model. |

## Supplementary tables

| Table | Inputs and population | Output and scope |
|---|---|---|
| S1 | Feature schema and A/B or A/B/C covariance matrices | `protocols/fields.json`, `pca`. Recompute top-15 and retained variance from matrices. Building these matrices and estimating structural bootstrap stability from source rows require restricted features. |
| S2 | Five primary DeepSeek runs before exclusions | `reported/run_provenance.csv` records published run dates, counts and serving fingerprint prefixes. `protocols/run_metadata.json` gives additional archived run-level metadata. |
| S3 | W/P flag combinations on the common 5,000 | `design_checks.initial_flag_strata` gives the four cells and both change counts. |
| S4 | W → A1 on 13,020 | `protocol_transitions.W->A1.matrix`. |
| S5 | W → C2 on 13,020 | `protocol_transitions.W->C2.matrix`. |
| S6 | W → P on 5,000 | `protocol_transitions.W->P.matrix`. |
| S7 | P → C4 on 5,000 | `protocol_transitions.P->C4.matrix`. |
| S8 | Full case set, weekly state, tie, pilot and combined exclusions | `design_checks.sensitivity`. Recompute each denominator and its shared-flag subset with four released indicators. |
| S9 | Enriched changes and shared-flag releases under each exclusion | `design_checks.sensitivity` gives changed counts, shared denominators and releases. `reported/appendix.json → sensitivity` also contains the corresponding transition matrices. |
| S10 | Four paired three-class matrices, 12 tests in one Holm family | `tables/table_S10.csv`. Exact McNemar, Stuart–Maxwell and Bowker diagnostics. |
| S11 | Five requested temperatures, five DeepSeek conditions and four comparisons | `design_checks.temperature_dispersion / paired_temperature / unchanged_profiles`. |
| S12 | Four placebo-dose groups on 5,000 DeepSeek accounts | `paired_effects.placebo` and `reported/placebo.json → dose`. |
| S13 | Human review allocation from a 13,000-account sampling frame | `data/reference_allocation.csv` contains frame size, base allocation, additions and selections by stratum. |
| S14 | Base vs targeted reference allocation, determinate pairs | `reported/reference_summary.json → final_reference.agreement`. |
| S15 | Selected, completed and determinate cases by stratum | `data/reference_allocation.csv`. Summing gives 554 selected, 554 completed and 548 determinate. |
| S16 | Paired human agreement before and after each intervention | `reported/reference_summary.json → final_reference.agreement`. Gain, loss and denominator by frame. |
| S17 | Design-weighted estimates on the base allocation | `reported/reference_summary.json → final_reference.weighted`. Restricted program reconstructs the estimates and intervals. |
| S18 | Historical profile policy and nominal accounting convention | `protocols/README.md`, `protocols/historical_sources.json`, `protocols/source_reference.json`. Rule documentation, file fingerprints, pooled descriptive statistics and offline field comparison. Original policy generators, candidate strings and source rows are outside this release. |
| S19 | Changed fields on 13,020 and on the 5,000 subset | `design_checks.field_exposure` from unlinked combinations of differing field names. |
| S20 | R01–R29 and pilots as archived, before example exclusions | `reported/run_inventory.csv` gives recorded scope and count for each historical run. R15 reuses R12 votes. R09 has only partial aggregate coverage. |
| S21 | Five early runs, 13,026 archived accounts | `reported/early_run_distributions.csv`. These counts precede the six core-example exclusions. |
| S22 | W and P with successful responses at all five requested temperatures | `tables/table_S22.csv` includes all ten pairs, the four comparisons with 0.3 and five flagged shares. The common five-temperature subsets contain 641 and 123 accounts. |
| S23 | GLM placebo by 0, 1–4, 5–8 or 9–12 differing fields | `tables/table_S23.csv` gives stratum size, both numerator/denominator pairs, rate differences and intervals. |
| S24 | Historical source populations and overlap filters | `data/pca_ab.json`, `data/pca_abc.json`, data dictionary and `protocols/source_reference.json`. A and B contribute 12,981 and 12,960 structural rows. The B prompt archive has 13,026 accounts. Original upstream sampling and identity resolution are restricted or unrecorded. |

## Figures

| Figure | Generated PDF | Source of plotted values |
|---|---|---|
| 1 | `label_distributions.pdf` | Public labels in W, A1, C2, P and C4. |
| 2 | `manipulability_strata.pdf` | Public before/after decisions and five pre-edit votes on own flags. |
| 3 | `net_effect_populations.pdf` | Paired edit estimates for five populations in `reported/paired_edits.json`; account-level point checks in the main analysis. |
| 4 | `vote_threshold_roc.pdf` | ROC thresholds from the two class histograms on 147 enriched-base reference cases, with the archived aggregate decision point. |
| S1 | `human_agreement_changes.pdf` | Group counts of agreement gained and lost under all selected and random-base allocations. |

## Results reported in prose

- **Demonstration sensitivity.** `design_checks.demonstration_exclusion` subtracts the archived two-account overlap matrix from the R07→R10 matrix. The public file also records candidate-pool sizes and six displayed positions under the pilot variants. Original example identities and text are restricted.
- **Supervised comparisons.** `supervised.repeat_averages` and `supervised.permutation` reconstruct mean evaluation metrics and the corrected permutation tail from aggregate repeat statistics. `reported/supervised_summary.json` includes paired intervals and edit-response summaries. Training and feature replay require the restricted package. [Restricted-input commands](supervised/README.md)
- **GLM human-reference comparison.** `reference_metrics.glm_youden_j` uses released confusion counts on the enriched random base. The archived paired intervals are in `reported/glm53_reference.json`.
