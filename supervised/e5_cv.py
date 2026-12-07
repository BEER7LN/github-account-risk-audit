from __future__ import annotations
import csv
import gzip
import warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from e5_inputs import Package, target, write_json

CS = (0.01, 0.1, 1.0, 10.0)
ARMS = ("shared3", "added12", "top15", "all35")


def matrix(package: Package, ids: list[str], columns: list[str]) -> np.ndarray:
    return np.array(
        [[float(package.features[a][c]) for c in columns] for a in ids], dtype=float
    )


def labels_and_strata(
    package: Package, ids: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.array(
        [target(package.reference[a]["human_label"]) for a in ids], dtype=int
    )
    strata = np.array(
        [f"{package.reference[a]['pool']}|{label}" for a, label in zip(ids, labels)]
    )
    return (labels, strata)


def lr(c: float) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "lr",
                LogisticRegression(
                    solver="lbfgs",
                    class_weight="balanced",
                    fit_intercept=True,
                    max_iter=5000,
                    tol=1e-06,
                    C=c,
                ),
            ),
        ]
    )
    actual = model.get_params()
    if any(
        (
            actual[f"lr__{key}"] != value
            for key, value in (
                ("solver", "lbfgs"),
                ("class_weight", "balanced"),
                ("fit_intercept", True),
                ("max_iter", 5000),
                ("tol", 1e-06),
                ("C", c),
            )
        )
    ):
        raise ValueError("Logistic regression parameters changed")
    return model


def fit(model, x: np.ndarray, y: np.ndarray, *, learner: str):
    if len(set(y)) != 2:
        raise ValueError("Training fold missing a class")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        if learner == "GB":
            model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            model.fit(x, y)
    return model


def risk(model, x: np.ndarray) -> np.ndarray:
    classes = (
        model.classes_
        if hasattr(model, "classes_")
        else model.named_steps["lr"].classes_
    )
    return model.predict_proba(x)[:, list(classes).index(1)]


def stratify(ids: list[str], strata: np.ndarray, n: int, seed: int):
    splitter = StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    return list(splitter.split(np.arange(len(ids)), strata))


def select_c(
    package: Package,
    columns: list[str],
    train_ids: list[str],
    y: np.ndarray,
    strata: np.ndarray,
    seed: int,
    targeted: bool = False,
) -> tuple[float, dict]:
    inner = stratify(train_ids, strata, 5, seed)
    base = matrix(package, train_ids, columns)
    t_ids = package.populations["T"] if targeted else []
    tx = matrix(package, t_ids, columns) if targeted else None
    ty = labels_and_strata(package, t_ids)[0] if targeted else None
    grid = {}
    for c in CS:
        scores = []
        for i, j in inner:
            if set(np.unique(y[j])) != {0, 1}:
                raise ValueError("Inner validation fold missing a class")
            if targeted and set((train_ids[k] for k in j)) & set(t_ids):
                raise ValueError("T overlaps an inner validation fold")
            x_fit = np.concatenate((base[i], tx)) if targeted else base[i]
            y_fit = np.concatenate((y[i], ty)) if targeted else y[i]
            fitted = fit(lr(c), x_fit, y_fit, learner="LR")
            scores.append(
                float(balanced_accuracy_score(y[j], risk(fitted, base[j]) >= 0.5))
            )
        grid[c] = float(np.mean(scores))
    best = min((c for c in CS if max(grid.values()) - grid[c] <= 1e-12))
    return (best, {str(c): grid[c] for c in CS})


def folds_for(package: Package, y: np.ndarray | None = None) -> list[dict]:
    ids = package.populations["V"]
    real, _ = labels_and_strata(package, ids)
    used = real if y is None else y
    strata = np.array(
        [f"{package.reference[a]['pool']}|{int(label)}" for a, label in zip(ids, used)]
    )
    return [
        {
            "repeat": r,
            "fold": k,
            "train_ids": [ids[j] for j in train],
            "test_ids": [ids[j] for j in test],
        }
        for r in range(10)
        for k, (train, test) in enumerate(stratify(ids, strata, 5, 100 + r), 1)
    ]


def learner_model(name: str, r: int, k: int):
    seed = 20261123 + 100 * r + k
    if name == "RF":
        return RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=5,
            max_features="sqrt",
            bootstrap=True,
            class_weight="balanced",
            n_jobs=1,
            random_state=seed,
        )
    if name == "GB":
        return GradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            n_estimators=200,
            max_depth=2,
            min_samples_leaf=10,
            subsample=1.0,
            max_features=None,
            random_state=seed,
        )
    raise ValueError(name)


def out_of_fold(
    package: Package,
    folds: list[dict],
    learner: str,
    arm: str,
    training: str,
    permuted_y: np.ndarray | None = None,
) -> tuple[np.ndarray, list[dict]]:
    ids = package.populations["V"]
    id_index = {a: i for i, a in enumerate(ids)}
    true_y, _ = labels_and_strata(package, ids)
    fit_y = true_y if permuted_y is None else permuted_y
    x = matrix(package, ids, package.arms[arm])
    targeted = training == "base_plus_targeted"
    tx = (
        matrix(package, package.populations["T"], package.arms[arm])
        if targeted
        else None
    )
    ty = labels_and_strata(package, package.populations["T"])[0] if targeted else None
    prediction = np.full((10, len(ids)), np.nan)
    selected = []
    for fold in folds:
        r, k = (fold["repeat"], fold["fold"])
        train_ids = fold["train_ids"]
        tr = np.array([id_index[a] for a in train_ids])
        te = np.array([id_index[a] for a in fold["test_ids"]])
        if set(train_ids) & set(fold["test_ids"]) or (
            targeted
            and set(package.populations["T"]) & (set(train_ids) | set(fold["test_ids"]))
        ):
            raise ValueError("Training/test ID leakage")
        c = None
        grid = None
        if learner == "LR":
            strata = np.array(
                [
                    f"{package.reference[a]['pool']}|{fit_y[i]}"
                    for a, i in zip(train_ids, tr)
                ]
            )
            c, grid = select_c(
                package,
                package.arms[arm],
                train_ids,
                fit_y[tr],
                strata,
                10000 + 100 * (100 + r) + k,
                targeted,
            )
            model = lr(c)
        else:
            model = learner_model(learner, r, k)
        xx = np.concatenate((x[tr], tx)) if targeted else x[tr]
        yy = np.concatenate((fit_y[tr], ty)) if targeted else fit_y[tr]
        fit(model, xx, yy, learner=learner)
        prediction[r, te] = risk(model, x[te])
        selected.append(
            {
                "repeat": r,
                "fold": k,
                "C": c,
                "inner_BA_by_C": grid,
                "learner": learner,
                "arm": arm,
                "training": training,
            }
        )
    if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
        raise ValueError("Missing or invalid out-of-fold predictions")
    return (prediction, selected)


def measures(y: np.ndarray, scores: np.ndarray) -> dict:
    if set(y) != {0, 1}:
        raise ValueError("Cannot evaluate one-class sample")
    pred = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return {
        "AUC": float(roc_auc_score(y, scores)),
        "BA": float(balanced_accuracy_score(y, pred)),
        "TPR": tp / (tp + fn),
        "TNR": tn / (tn + fp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def boot_indices(
    ids: list[str], package: Package, seed: int, n_boot: int = 10000
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(seed)
    blocks = [
        [i for i, a in enumerate(ids) if package.reference[a]["pool"] == pool]
        for pool in sorted({package.reference[a]["pool"] for a in ids})
    ]
    indices = np.concatenate(
        [
            rng.choice(block, size=(n_boot, len(block)), replace=True)
            for block in blocks
        ],
        axis=1,
    )
    y = labels_and_strata(package, ids)[0]
    valid = np.any(y[indices] == 0, axis=1) & np.any(y[indices] == 1, axis=1)
    return (indices[valid], int(np.sum(~valid)))


def ci(values: np.ndarray) -> list[float] | None:
    return (
        [float(x) for x in np.percentile(values, [2.5, 97.5])] if len(values) else None
    )


def bootstrap_auc_delta(
    y: np.ndarray, top: np.ndarray, shared: np.ndarray, sample: np.ndarray
) -> dict:
    values = []
    for row in sample:
        yy = y[row]
        n_pos = int(sum(yy == 1))
        n_neg = len(yy) - n_pos
        offset = n_pos * (n_pos + 1) / 2
        scores = []
        for a, b in zip(top[:, row], shared[:, row]):
            auc_a = (np.sum(rankdata(a)[yy == 1]) - offset) / (n_pos * n_neg)
            auc_b = (np.sum(rankdata(b)[yy == 1]) - offset) / (n_pos * n_neg)
            scores.append(float(auc_a - auc_b))
        values.append(float(np.mean(scores)))
    return {"interval": ci(np.array(values)), "valid_draws": len(values)}


def bootstrap_ba_values(
    y: np.ndarray, pred: np.ndarray, sample: np.ndarray
) -> np.ndarray:
    if pred.ndim == 1:
        pred = pred[None, :]
    yy = y[sample]
    pp = pred[:, sample]
    pos = (yy == 1)[None, :, :]
    neg = ~pos
    return (
        (
            np.sum((pp == 1) & pos, axis=2) / np.sum(pos, axis=2)
            + np.sum((pp == 0) & neg, axis=2) / np.sum(neg, axis=2)
        )
        / 2
    ).mean(axis=0)


def bootstrap_ba(
    y: np.ndarray, pred: np.ndarray, sample: np.ndarray
) -> list[float] | None:
    return ci(bootstrap_ba_values(y, pred, sample))


def run_cv(
    package: Package,
    run_dir: Path,
    *,
    permutations: int = 200,
    bootstrap_draws: int = 10000,
    quick: bool = False,
) -> dict:
    ids = package.populations["V"]
    vp = package.populations["VP"]
    vi = np.array([ids.index(a) for a in vp])
    y = labels_and_strata(package, ids)[0]
    folds = folds_for(package)
    write_json(run_dir / "folds.json", folds)
    configurations = [("LR", arm, "base_only") for arm in ARMS]
    if not quick:
        configurations += [("LR", arm, "base_plus_targeted") for arm in ARMS]
        configurations += [
            (learner, arm, "base_only") for learner in ("RF", "GB") for arm in ARMS
        ]
    metrics = {}
    predicted = {}
    options = []
    with gzip.open(
        run_dir / "e5_oof.csv.gz", "wt", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "account_id",
                "learner",
                "arm",
                "training",
                "repeat",
                "p_risk",
                "predicted_y",
                "selected_C",
            ],
        )
        writer.writeheader()
        for learner, arm, training in configurations:
            prob, choices = out_of_fold(package, folds, learner, arm, training)
            options.extend(choices)
            key = f"{learner}|{arm}|{training}"
            predicted[key] = prob
            metrics[key] = {
                "V_per_repeat": [measures(y, p) for p in prob],
                "VP_per_repeat": [measures(y[vi], p[vi]) for p in prob],
            }
            for r in range(10):
                fold_c = {(s["repeat"], s["fold"]): s["C"] for s in choices}
                by_fold = {
                    account: fold_c[r, f["fold"]]
                    for f in folds
                    if f["repeat"] == r
                    for account in f["test_ids"]
                }
                for i, account in enumerate(ids):
                    writer.writerow(
                        {
                            "account_id": account,
                            "learner": learner,
                            "arm": arm,
                            "training": training,
                            "repeat": r,
                            "p_risk": format(prob[r, i], ".17g"),
                            "predicted_y": int(prob[r, i] >= 0.5),
                            "selected_C": by_fold[account],
                        }
                    )
    deltas = {}
    comparisons = {}
    for population, ix in (("V", np.arange(len(ids))), ("VP", vi)):
        base = metrics["LR|shared3|base_only"][f"{population}_per_repeat"]
        full = metrics["LR|top15|base_only"][f"{population}_per_repeat"]
        delta_auc = np.array([a["AUC"] - b["AUC"] for a, b in zip(full, base)])
        delta_ba = np.array([a["BA"] - b["BA"] for a, b in zip(full, base)])
        sample, invalid = boot_indices(
            [ids[i] for i in ix], package, 20261127, bootstrap_draws
        )
        auc_boot = bootstrap_auc_delta(
            y[ix],
            predicted["LR|top15|base_only"][:, ix],
            predicted["LR|shared3|base_only"][:, ix],
            sample,
        )
        pos = y[ix]
        llm_fields = ("W",) if population == "V" else ("W", "P", "C5", "C4")
        llm_ba = {}
        for label in llm_fields:
            pred = np.array(
                [
                    int(
                        (
                            package.c5[a]["C5"]
                            if label == "C5"
                            else package.outcomes[a][label]
                        )
                        != "Benign"
                    )
                    for a in [ids[i] for i in ix]
                ]
            )
            llm_ba[label] = {
                "BA": float(balanced_accuracy_score(pos, pred)),
                "CI95": bootstrap_ba(pos, pred, sample),
            }
        model_ba = {
            arm: {
                "BA": float(
                    np.mean(
                        [
                            m["BA"]
                            for m in metrics[f"LR|{arm}|base_only"][
                                f"{population}_per_repeat"
                            ]
                        ]
                    )
                ),
                "CI95": bootstrap_ba(
                    pos,
                    (predicted[f"LR|{arm}|base_only"][:, ix] >= 0.5).astype(int),
                    sample,
                ),
            }
            for arm in ARMS
        }
        ba_top = bootstrap_ba_values(
            pos, (predicted["LR|top15|base_only"][:, ix] >= 0.5).astype(int), sample
        )
        ba_shared = bootstrap_ba_values(
            pos, (predicted["LR|shared3|base_only"][:, ix] >= 0.5).astype(int), sample
        )
        deltas[population] = {
            "delta_AUC": float(np.mean(delta_auc)),
            "delta_BA": float(np.mean(delta_ba)),
            "delta_AUC_per_repeat": delta_auc.tolist(),
            "delta_BA_per_repeat": delta_ba.tolist(),
            "delta_AUC_CI95": auc_boot["interval"],
            "delta_BA_CI95": ci(ba_top - ba_shared),
            "invalid_bootstrap_draws": invalid,
            "bootstrap_draws_valid": auc_boot["valid_draws"],
        }
        comparisons[population] = {"LLM_BA": llm_ba, "LR_BA": model_ba}
    perm_scores = []
    if not quick:
        rng = np.random.default_rng(20261128)
        by_pool = {
            pool: np.array(
                [i for i, a in enumerate(ids) if package.reference[a]["pool"] == pool]
            )
            for pool in sorted({package.reference[a]["pool"] for a in ids})
        }
        for b in range(1, permutations + 1):
            perm = y.copy()
            for indices in by_pool.values():
                perm[indices] = rng.permutation(y[indices])
            prob, _ = out_of_fold(
                package, folds_for(package, perm), "LR", "added12", "base_only", perm
            )
            stat = float(np.mean([measures(perm, p)["BA"] for p in prob]))
            perm_scores.append({"permutation": b, "mean_BA": stat})
    with (run_dir / "e5_permutations.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["permutation", "mean_BA"])
        writer.writeheader()
        writer.writerows(perm_scores)
    observed = float(
        np.mean([m["BA"] for m in metrics["LR|added12|base_only"]["V_per_repeat"]])
    )
    result = {
        "per_configuration": {},
        "primary_comparison": deltas,
        "LLM_comparison": comparisons,
        "permutation": {
            "observed_mean_BA": observed,
            "n": len(perm_scores),
            "p_one_sided": (1 + sum((x["mean_BA"] >= observed for x in perm_scores)))
            / (1 + len(perm_scores))
            if perm_scores
            else None,
            "null": "pool-conditional label exchangeability for LR/base_only/added12",
        },
        "selected_hyperparameters": options,
    }
    for key, values in metrics.items():
        result["per_configuration"][key] = {
            population: {
                "per_repeat": scores,
                "mean": {
                    name: float(np.mean([s[name] for s in scores]))
                    for name in ("AUC", "BA", "TPR", "TNR")
                },
                "sd_across_repeats": {
                    name: float(np.std([s[name] for s in scores], ddof=1))
                    for name in ("AUC", "BA")
                },
            }
            for population, scores in values.items()
        }
    write_json(run_dir / "e5_analysis.json", result)
    return result
