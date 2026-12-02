import math


def require(ok, message):
    if not ok:
        raise ValueError(message)


def auc(y, p):
    ordered = sorted(zip(p, y))
    positive = sum(y)
    negative = len(y) - positive
    require(positive and negative, "E5 missing evaluation class")
    ranks, i = (0.0, 0)
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        ranks += sum((v for _, v in ordered[i:j])) * ((i + 1 + j) / 2)
        i = j
    return (ranks - positive * (positive + 1) / 2) / (positive * negative)


def measures(y, p):
    pred = [v >= 0.5 for v in p]
    tp = sum((a == 1 and b for a, b in zip(y, pred)))
    tn = sum((a == 0 and (not b) for a, b in zip(y, pred)))
    fn, fp = (sum(y) - tp, len(y) - sum(y) - tn)
    return {
        "AUC": auc(y, p),
        "BA": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        "TPR": tp / (tp + fn),
        "TNR": tn / (tn + fp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def predict(model, values):
    z = model["intercept"] + sum(
        (
            c * ((x - m) / s)
            for c, x, m, s in zip(
                model["coefficient"],
                values,
                model["scaler_mean"],
                model["scaler_scale"],
            )
        )
    )
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
