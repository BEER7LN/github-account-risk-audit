# Data and code availability

This release includes the analysis implementation, prompt templates, offline edit rules, pseudonymized recorded model judgments and temperatures, aggregate PCA inputs, historical bootstrap count summaries and aggregate results. The public analysis reproduces model-output comparisons without contacting a model provider.

Original GitHub identifiers, the identity crosswalk, profile and demonstration text, raw API envelopes, human reference labels at account level and reviewer administration records are withheld. Account-level risk judgments can expose individuals when linked to the original records. The human-reference and supervised results are supplied as aggregate statistics. Independent rescoring against the human reference and retraining on individual labels require restricted inputs.

The MIT license in [LICENSE](LICENSE) covers the project software. It grants no rights to third-party GitHub content, upstream datasets or model providers' materials. The source pools and model-produced labels have distinct provenance. Published outputs are historical research observations.

For citation, use the paper title and the exact commit or release of this repository used in the analysis.

## Material available with version 1.1.0

The versioned GitHub archive contains the pseudonymized GLM response history, random-ID placebo pairs, sensitivity indicators, unlinked field-pattern counts, group-level human-reference counts and supervised repeat statistics. Each of these inputs is small enough to travel with the code. The tag, file checksums and within-release IDs allow the public numerical analyses to be repeated offline. The restricted human-reference and supervised analysis programs accept a separately supplied copy of the original package. This repository distributes no account-level human ratings, feature vectors or donor profile contents.

For the offline edits, this release provides condition definitions, a structured-field comparison program and synthetic example, pooled source-A/B descriptive distributions, historical file fingerprints and measurements of the resulting differences. The original policy generators, candidate strings, edit builders, and source/edited profiles are outside the public release. Historical file fingerprints support version identification for a holder of the source. The public materials support analysis of the recorded edits and model judgments. Reconstructing the original edits and repeating historical inference require additional materials. [Protocol resources](protocols/README.md)
