# Protocols

The JSON templates contain the archived system text, ordered example labels and target template. The example profiles and target values have been withheld. The label-only examples in the JSON specify the ordering of demonstrations. The scoring module includes the archived label parser, plurality rule and paper-profile target renderer, extracted from the experiment implementation.

| Condition | Model and input |
|---|---|
| W, Wr | DeepSeek profile-only protocol with six demonstrations (v10), archived and same-input rerun |
| A1 (S) | Source-list repository count added to the target and all six demonstrations (v11) |
| C2 (WJ) | Joint offline edit to the WWW profile fields, with W's system and demonstrations |
| P, Pr | Original profile plus behavioural statistics (v12), archived and same-input rerun |
| C4 (PJ) | Enriched protocol with the joint profile and behavioural edit |
| C5 | Edited profile with the account's own twelve original appended values |
| F, G | Original and edited profile with the same donor's twelve appended values. The three shared profile counts retain the recipient's corresponding values. |
| R02 | GPT-5.4, general trust system with nine demonstrations (v1_general) |
| R05, R06, R07, R08 | GPT-5.4, GLM-5.3-Flash, GLM-5.3, MiniMax-M2.7 respectively. All four use the paper system and the same nine demonstrations (v1_paper). |
| R10, R11 | GLM-5.3 with the source count in the target only, then with the two target date fields removed |
| swapped, demo_count | DeepSeek with two displayed demonstration labels exchanged, then with the count shown in the demonstrations only. The latter is a partial run. |

The input schema and behavioural definitions are in [fields.json](fields.json) and [v12.json](v12.json). “Malware Repositories” denotes a count derived from a source list. It does not independently verify an account's actions. The P protocol changes the system definitions and examples as well as the target fields.

## Offline edit rules

The profile policy assigns rules by original age (under 365 days, 365–1,824 days, or at least 1,825 days). Name, email and company rules fill eligible missing values. Location and the social handle use fill/clear/fill across the three bands. Missing biographies and blog URLs use frozen candidate lists. The two older groups can clear a true hiring flag. The original creation date, profile type and follower count remain fixed. Following and public repository counts move towards source-A reference boundaries, capped at 20 and 10 changes. Username and update date have linked rules. The source pools define the rule references. The simulation does not establish that a profile assertion is accurate.

C4 adds a simulated activity package and recomputes dependent features and units. Where the archived contribution state leaves the underlying count ambiguous, the policy retains that state. C5 keeps the twelve appended values fixed while applying the same profile edit. F and G reuse a fixed permutation without self-donations. Equal feature vectors can occur across distinct donors. The public row records only the number of differing fields.

The controls Wr and Pr and the placebo were collected on 25 November 2026. One rerun per input can capture both output variation and service drift. Full independent inference on the historical inputs would require access to the withheld profile text and original demonstrations.

## Second-model and historical materials

R23–R29 apply W, C2, P, C4, C5, F and G to GLM-5.3 using the respective six-demonstration protocols. The selected outcome is the last successful response at requested temperature 0.3 for an account and condition. Among W/P accounts with additional successful responses at other requested temperatures, the repeat release is the fraction of those responses labeled Benign, averaged with equal weight across eligible flagged accounts. The dose calculation pairs F and G on the same recipient and donor. In Table 8, the single-response columns compare placebo release to release from the original P flags. The DeepSeek five-vote column uses the Pr flags in that comparison. [Historical run metadata](run_metadata.json)

The historical source manifest records SHA-256 digests and byte lengths under the original filenames or archive-relative roles. Source-A/B statistics report the pooled user distributions by field. The implementation resources available here cover request scoring, outcome selection, offline difference accounting and statistical evaluation. Original generators, builders, stratum-specific decision resources and candidate text are outside this distribution. To check the field-comparison convention on synthetic input, run `python protocols/field_audit.py protocols/example_pair.json`. It reports two differing fields. Table S19 uses unlinked observed field combinations from the historical ledger. These counts describe recorded differences in fields. They do not measure platform actions or user effort. [Historical source fingerprints](historical_sources.json) · [Pooled field statistics](source_reference.json)
