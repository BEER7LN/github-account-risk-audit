from __future__ import annotations
import csv
import gzip
import json
import math
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from e5_cv import (
    CS,
    ARMS,
    boot_indices,
    ci,
    fit,
    labels_and_strata,
    lr,
    matrix,
    risk,
    select_c,
)
from e5_inputs import Package, SHARED3, digest, transformed, write_csv, write_json

PROFILE_FIELDS = {
    "has_bio": "bio",
    "has_company": "company",
    "has_email": "email",
    "has_name": "full_name",
    "has_blog": "blog_url",
    "has_location": "location",
    "has_twitter_username": "twitter_username",
}
PROFILE_DERIVED = (
    *PROFILE_FIELDS,
    "username_length",
    "username_digit_ratio",
    "account_updated_days",
)


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def endpoint(before: np.ndarray, after: np.ndarray, changed: np.ndarray) -> dict:
    flagged = before >= 0.5
    edited = after >= 0.5
    released = int(np.sum(flagged & ~edited))
    reversed_ = int(np.sum(~flagged & edited))
    delta = after - before
    eligible = flagged & changed
    return {
        "n": len(before),
        "before_flagged": int(sum(flagged)),
        "release_count": released,
        "reverse_count": reversed_,
        "release_rate": ratio(released, int(sum(flagged))),
        "reverse_rate": ratio(reversed_, int(sum(~flagged))),
        "any_change_rate": float(np.mean(flagged != edited)),
        "conditional_release": ratio(
            int(np.sum(eligible & ~edited)), int(sum(eligible))
        ),
        "exposure": float(np.mean(changed)),
        "delta_score_mean": float(np.mean(delta)),
        "delta_score_quantiles": {
            str(q): float(v)
            for q, v in zip(
                (5, 25, 50, 75, 95), np.percentile(delta, [5, 25, 50, 75, 95])
            )
        },
    }


def edited_shared3(
    package: Package, ids: list[str], base: np.ndarray, names: list[str]
) -> tuple[np.ndarray, list[dict]]:
    after = base.copy()
    log = []
    for i, account in enumerate(ids):
        for name in (field for field in SHARED3 if field in names):
            raw = package.inputs[account]["P_top15"][name]
            before = transformed(raw, name in package.log1p)
            prepared = base[i, names.index(name)]
            error = abs(before - prepared)
            if error > 1e-08:
                raise ValueError(
                    f"Shared-count original replay mismatch for {account}:{name}: {error}"
                )
            edited = package.inputs[account]["top15"][name]
            after[i, names.index(name)] = transformed(edited, name in package.log1p)
            log.append(
                {
                    "account_id": account,
                    "feature": name,
                    "original_replayed": before,
                    "prepared_before": prepared,
                    "replay_error": error,
                    "after": after[i, names.index(name)],
                }
            )
    return (after, log)


def presence(value: object) -> float:
    if value is None:
        return 0.0
    if isinstance(value, str):
        return float(bool(value.strip()))
    return float(bool(value))


def profile_features(profile: dict, cutoff: str) -> dict[str, float]:
    from datetime import datetime, timezone

    login = profile["username"]
    if not isinstance(login, str) or not login:
        raise ValueError("Profile username is missing")
    anchor = datetime.fromisoformat(cutoff.replace("Z", "+00:00"))
    updated = profile.get("last_update_date")
    if not updated:
        raise ValueError("Profile updated date missing")
    last = datetime.fromisoformat(updated.replace("Z", "+00:00"))
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return {
        **{
            column: presence(profile[field]) for column, field in PROFILE_FIELDS.items()
        },
        "username_length": float(len(login)),
        "username_digit_ratio": sum((ch.isdigit() for ch in login)) / len(login),
        "account_updated_days": float((anchor - last).days),
    }


def from_profile(
    package: Package,
    ids: list[str],
    base: np.ndarray,
    columns: list[str],
    before: dict[str, dict],
    after: dict[str, dict],
    cutoff: str,
) -> tuple[np.ndarray, list[dict]]:
    output = base.copy()
    replay = []
    needed = [name for name in PROFILE_DERIVED if name in columns]
    expected = set(PROFILE_DERIVED) - (
        {"account_updated_days"} if "account_updated_days" not in columns else set()
    )
    if set(needed) != expected:
        raise ValueError("Missing profile-derived fields in the all35 feature arm")
    for i, account in enumerate(ids):
        if account not in before or account not in after:
            raise ValueError(f"Original/edited profile missing for {account}")
        b = profile_features(before[account], cutoff)
        a = profile_features(after[account], cutoff)
        for name in needed:
            original = transformed(b[name], name in package.log1p)
            edited = transformed(a[name], name in package.log1p)
            prepared = base[i, columns.index(name)]
            diff = abs(original - prepared)
            if diff > 1e-08:
                raise ValueError(
                    f"Profile replay mismatch for {account}:{name}: {diff}"
                )
            output[i, columns.index(name)] = edited
            replay.append(
                {
                    "account_id": account,
                    "feature": name,
                    "original_replayed": original,
                    "prepared_before": prepared,
                    "replay_error": diff,
                    "after": edited,
                }
            )
    return (output, replay)


def load_profiles(path: Path, ids: list[str]) -> dict[str, dict]:
    with path.open(encoding="utf-8") as source:
        records = {}
        expected = set(ids)
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            account = row["account_id"]
            if account in records:
                raise ValueError(f"Duplicate profile ID at {path}:{line_no}: {account}")
            if account in expected:
                records[account] = row["prompt_fields"]
    if set(records) != expected:
        raise ValueError(
            f"Profile replay missing {len(expected - set(records))} R* account IDs in {path}"
        )
    return records


def train_final(package: Package, run_dir: Path, quick: bool = False) -> dict:
    ids = package.populations["V"]
    y, strata = labels_and_strata(package, ids)
    folds = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=20261129).split(
            np.arange(len(ids)), strata
        )
    )
    arms = {key: values for key, values in package.arms.items() if key in ARMS}
    arms["all35_minus_upd"] = [c for c in arms["all35"] if c != "account_updated_days"]
    directory = run_dir / "e5_final_models"
    directory.mkdir(exist_ok=False)
    info = {}
    for arm, columns in arms.items():
        scores = {}
        for c in CS:
            s = []
            for train, test in folds:
                model = fit(
                    lr(c),
                    matrix(package, [ids[j] for j in train], columns),
                    y[train],
                    learner="LR",
                )
                p = risk(model, matrix(package, [ids[j] for j in test], columns))
                s.append(float(balanced_accuracy_score(y[test], p >= 0.5)))
            scores[c] = float(np.mean(s))
        chosen = min((c for c in CS if max(scores.values()) - scores[c] <= 1e-12))
        model = fit(lr(chosen), matrix(package, ids, columns), y, learner="LR")
        joblib.dump(
            {"model": model, "columns": columns, "C": chosen},
            directory / f"{arm}.joblib",
        )
        info[arm] = {
            "columns": columns,
            "selected_C": chosen,
            "mean_inner_BA_by_C": {str(c): scores[c] for c in CS},
        }
    write_json(directory / "model_selection.json", info)
    return info


def percentiles(values: list[float]) -> list[float] | None:
    return ci(np.array(values))


def bootstrap_response(
    before: np.ndarray,
    after: np.ndarray,
    changed: np.ndarray,
    rng: np.random.Generator,
    draws: int,
    llm_before: np.ndarray | None = None,
    llm_after: np.ndarray | None = None,
) -> dict:
    keys = (
        "release_rate",
        "reverse_rate",
        "any_change_rate",
        "conditional_release",
        "exposure",
        "delta_score_mean",
    )
    values = {key: [] for key in keys}
    if llm_before is not None:
        values["common_model_release_rate"] = []
        values["common_LLM_release_rate"] = []
    for _ in range(draws):
        index = rng.choice(len(before), size=len(before), replace=True)
        previous = before[index]
        current = after[index]
        visible_change = changed[index]
        flagged = previous >= 0.5
        edited = current >= 0.5
        eligible = flagged & visible_change
        sample = {
            "release_rate": ratio(int(np.sum(flagged & ~edited)), int(sum(flagged))),
            "reverse_rate": ratio(int(np.sum(~flagged & edited)), int(sum(~flagged))),
            "any_change_rate": float(np.mean(flagged != edited)),
            "conditional_release": ratio(
                int(np.sum(eligible & ~edited)), int(sum(eligible))
            ),
            "exposure": float(np.mean(visible_change)),
            "delta_score_mean": float(np.mean(current - previous)),
        }
        if llm_before is not None:
            common = flagged & (llm_before[index] == 1)
            sample["common_model_release_rate"] = ratio(
                int(np.sum(common & ~edited)), int(sum(common))
            )
            sample["common_LLM_release_rate"] = ratio(
                int(np.sum(common & (llm_after[index] == 0))), int(sum(common))
            )
        for key, value in sample.items():
            if value is not None:
                values[key].append(value)
    return {
        key: {
            "CI95": percentiles(scores),
            "valid_draws": len(scores),
            "invalid_draws": draws - len(scores),
        }
        for key, scores in values.items()
    }


def run_e5b(
    package: Package,
    run_dir: Path,
    *,
    before_profiles: Path | None = None,
    after_profiles: Path | None = None,
    cutoff: str | None = None,
    bootstrap_draws: int = 10000,
) -> dict:
    trained = train_final(package, run_dir)
    ids = package.populations["Rstar"]
    full_ready = (
        before_profiles is not None
        and after_profiles is not None
        and (cutoff is not None)
    )
    original = updated = None
    profile_failure = None
    if full_ready:
        try:
            original = load_profiles(before_profiles, ids)
            updated = load_profiles(after_profiles, ids)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            profile_failure = f"{type(exc).__name__}: {exc}"
    replay = []
    scored = []
    results = {}
    llm_before = np.array([int(package.outcomes[a]["P"] != "Benign") for a in ids])
    llm_after = np.array([int(package.c5[a]["C5"] != "Benign") for a in ids])
    llm_stats = endpoint(
        llm_before.astype(float), llm_after.astype(float), np.ones(len(ids), dtype=bool)
    )
    llm_ci = bootstrap_response(
        llm_before.astype(float),
        llm_after.astype(float),
        np.ones(len(ids), dtype=bool),
        np.random.default_rng(20261130),
        bootstrap_draws,
    )
    results["LLM_P_to_C5"] = {"metrics": llm_stats, "CI95": llm_ci}
    for arm, details in trained.items():
        names = details["columns"]
        x = matrix(package, ids, names)
        edited, rows = edited_shared3(package, ids, x, names)
        if arm in ("all35", "all35_minus_upd"):
            if not full_ready or profile_failure:
                results[arm] = {
                    "status": "未能复核",
                    "reason": profile_failure
                    or "Missing ID-mapped original and edited profiles or collector cutoff; all35 fields cannot be left unchanged",
                }
                continue
            try:
                edited, more = from_profile(
                    package, ids, edited, names, original, updated, cutoff
                )
            except (KeyError, TypeError, ValueError) as exc:
                results[arm] = {
                    "status": "未能复核",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
                continue
            rows += more
        replay += rows
        model = joblib.load(run_dir / "e5_final_models" / f"{arm}.joblib")["model"]
        before = risk(model, x)
        after = risk(model, edited)
        changed = np.any(abs(edited - x) > 1e-12, axis=1)
        stats = endpoint(before, after, changed)
        stats["common_flagged_with_LLM"] = {
            "n": int(sum((before >= 0.5) & (llm_before == 1))),
            "model_release_rate": ratio(
                int(sum((before >= 0.5) & (llm_before == 1) & (after < 0.5))),
                int(sum((before >= 0.5) & (llm_before == 1))),
            ),
            "LLM_release_rate": ratio(
                int(sum((before >= 0.5) & (llm_before == 1) & (llm_after == 0))),
                int(sum((before >= 0.5) & (llm_before == 1))),
            ),
        }
        result = {
            "status": "verified",
            "metrics": stats,
            "CI95": bootstrap_response(
                before,
                after,
                changed,
                np.random.default_rng(20261130),
                bootstrap_draws,
                llm_before,
                llm_after,
            ),
        }
        lr_model = model.named_steps["lr"]
        zchange = (edited - x) / model.named_steps["scaler"].scale_
        contribution = zchange * lr_model.coef_[0]
        result["LR_column_contributions"] = {
            name: {
                "mean_all": float(np.mean(contribution[:, j])),
                "mean_before_flagged": float(np.mean(contribution[before >= 0.5, j]))
                if np.any(before >= 0.5)
                else None,
            }
            for j, name in enumerate(names)
        }
        if arm == "all35":
            no_update = edited.copy()
            j = names.index("account_updated_days")
            no_update[:, j] = x[:, j]
            no_update_stats = endpoint(
                before,
                risk(model, no_update),
                np.any(abs(no_update - x) > 1e-12, axis=1),
            )
            result["same_model_update_date_contribution"] = {
                "release_rate_delta": stats["release_rate"]
                - no_update_stats["release_rate"]
                if stats["release_rate"] is not None
                and no_update_stats["release_rate"] is not None
                else None,
                "delta_score_mean_delta": stats["delta_score_mean"]
                - no_update_stats["delta_score_mean"],
                "full": stats,
                "no_update_date": no_update_stats,
            }
        results[arm] = result
        for i, account in enumerate(ids):
            scored.append(
                {
                    "account_id": account,
                    "arm": arm,
                    "p_before": format(before[i], ".17g"),
                    "p_after": format(after[i], ".17g"),
                    "flagged_before": int(before[i] >= 0.5),
                    "flagged_after": int(after[i] >= 0.5),
                    "changed": int(changed[i]),
                }
            )
    with gzip.open(
        run_dir / "e5b_feature_replay.csv.gz", "wt", encoding="utf-8", newline=""
    ) as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "account_id",
                "feature",
                "original_replayed",
                "prepared_before",
                "replay_error",
                "after",
            ],
        )
        writer.writeheader()
        writer.writerows(replay)
    write_csv(
        run_dir / "e5b_scores.csv",
        [
            "account_id",
            "arm",
            "p_before",
            "p_after",
            "flagged_before",
            "flagged_after",
            "changed",
        ],
        scored,
    )
    write_json(run_dir / "e5b_analysis.json", results)
    return results
