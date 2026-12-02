import math


def logsumexp(values):
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def exact_mcnemar_logp(b, c):
    """Two-sided exact binomial tail conditional on b+c discordant accounts."""
    n = b + c
    if not n:
        return 0.0
    k = min(b, c)
    terms = [
        math.lgamma(n + 1)
        - math.lgamma(j + 1)
        - math.lgamma(n - j + 1)
        - n * math.log(2)
        for j in range(k + 1)
    ]
    return min(0.0, math.log(2) + logsumexp(terms))


def log_chi2_sf(stat, df):
    """Only df=2 and 3 are needed by these fixed three-class tables."""
    assert stat >= 0 and df in (2, 3)
    t = stat / 2
    if df == 2:
        return -t
    if not t:
        return 0.0

    if t < 300:
        first = math.log(math.erfc(math.sqrt(t)))
    else:
        series = 1.0
        term = 1.0
        for k in range(1, 12):
            term *= -(2 * k - 1) / (2 * t)
            series += term
        first = -t - 0.5 * math.log(math.pi * t) + math.log(series)
    second = math.log(2) + 0.5 * math.log(t / math.pi) - t
    return logsumexp([first, second])


def diagnostics(table):
    row = [sum(r) for r in table]
    col = [sum(table[i][j] for i in range(3)) for j in range(3)]

    d = [row[j] - col[j] for j in range(2)]
    v00 = row[0] + col[0] - 2 * table[0][0]
    v11 = row[1] + col[1] - 2 * table[1][1]
    v01 = -table[0][1] - table[1][0]
    det = v00 * v11 - v01 * v01
    assert det > 0, "Stuart-Maxwell covariance must be full rank"
    sm = (v11 * d[0] ** 2 - 2 * v01 * d[0] * d[1] + v00 * d[1] ** 2) / det
    b = table[0][1] + table[0][2]
    c = table[1][0] + table[2][0]
    totals = [table[i][j] + table[j][i] for i in range(3) for j in range(i + 1, 3)]
    assert all(totals), "All three unordered pairs must have observations"
    bowker = math.fsum(
        (table[i][j] - table[j][i]) ** 2 / (table[i][j] + table[j][i])
        for i in range(3)
        for j in range(i + 1, 3)
    )
    return {
        "matrix": table,
        "row_margins": row,
        "column_margins": col,
        "mcnemar": {
            "discordant_benign_to_nonbenign": b,
            "discordant_nonbenign_to_benign": c,
            "statistic_min_discordant": min(b, c),
            "method": "two-sided exact binomial",
            "log_p": exact_mcnemar_logp(b, c),
        },
        "stuart_maxwell": {"statistic": sm, "df": 2, "log_p": log_chi2_sf(sm, 2)},
        "bowker": {
            "statistic": bowker,
            "df": 3,
            "log_p": log_chi2_sf(bowker, 3),
            "unordered_pair_totals": totals,
            "sparse_null_cell_expected_below_5": min(totals) < 10,
        },
    }


def paired_tests(pairs):
    out = {"comparisons": {}}
    family = []
    for key in ("W->A1", "W->C2", "W->P", "P->C4"):
        pair = pairs[key]
        matrix = [[pair["matrix"].get(a + "->" + b, 0) for b in "BLM"] for a in "BLM"]
        rec = diagnostics(matrix)
        rec["n"] = pair["n"]
        out["comparisons"][key] = rec
        family.extend(rec[name] for name in ("mcnemar", "stuart_maxwell", "bowker"))
    prev = -math.inf
    for rank, test in enumerate(sorted(family, key=lambda t: t["log_p"])):
        adjusted = min(0.0, max(prev, test["log_p"] + math.log(len(family) - rank)))
        test["holm_log_p"] = adjusted
        test["log10_p"] = test["log_p"] / math.log(10)
        test["holm_log10_p"] = adjusted / math.log(10)
        prev = adjusted
    return out["comparisons"]
