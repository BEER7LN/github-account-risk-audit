# Reference and supervised experiments

The public command in the repository root recalculates ROC thresholds, AUC and Youden’s J from released class histograms or confusion counts. It also calculates supervised metrics from repeat-level aggregates. Individual reference labels and profile vectors are restricted. The scripts below accept the historical package when a researcher has authorized access to it. No sign-up or data transfer is part of the public command.

## Human reference

Run `python reference/calculate.py --package PATH_TO_PACKAGE` from the repository root with Python 3.12. The input directory contains `04_reference/final_reference.csv`, `01_runs/accounts.csv.gz` and `01_runs/votes/{W,A1,C2,P,C4,C5}.csv.gz`. The program pairs votes and labels internally, calculates metrics and checks the complete archived final-reference summary, including the 20,000-draw paired bootstrap. The allocation has 554 selected accounts. Comparisons use their eligible determinate subset, including 296 in the random base and 147 in the enriched random base.

## Supervised training and edit-response evaluation

Use a separate Python 3.12 environment. The historical training stack and the public plotting stack use different NumPy versions.

```sh
python -m pip install -r supervised/requirements.txt
python supervised/train.py --package PATH_TO_PACKAGE
python supervised/train.py --package PATH_TO_PACKAGE --output NEW_PRIVATE_OUTPUT_DIRECTORY
```

The first command after installation validates the feature schema, population membership and class counts. The second performs repeated nested cross-validation, the pool-conditional permutation test and offline before/after scoring. It creates identifier-linked predictions and fitted models in the designated private output directory.

The loader reads the jointly finalized labels in `04_reference/final_reference.csv`. Using the November 16 label file changes the task. Other required files are `01_runs/accounts.csv.gz`, `03_pca/ab_prepared.csv.gz`, `03_pca/ab_schema.json`, `05_supervised/c5_outcomes.csv`, `02_edits/inputs/C5.jsonl.gz` and `05_supervised/inputs/{before,after}.jsonl.gz`. The base validation set has 295 accounts (101 reference-positive), the targeted set 251 (151 positive), the enriched validation subset 147 (53 positive), and the offline edit-response frame 4,831.

The released aggregate repeat scores recover the archived mean AUC for each model and feature set. A separate Windows refit on the restricted final labels returned logistic-regression AUCs of 0.497568, 0.580678, 0.559684 and 0.635746 for the three shared features, twelve added features, top 15 and all 35. The archived value for the twelve added features is 0.580660. Both values round to 0.581. The difference is preserved here so that comparisons at six decimal places have a documented reference.
