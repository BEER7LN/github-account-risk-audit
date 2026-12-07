from copy import deepcopy

import matplotlib

matplotlib.use("Agg")


def render(out, result, paired, reference):
    out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context():
        from analysis.plots import distributions

        distributions.draw(out, result["model_distributions"])
    with matplotlib.rc_context():
        from analysis.plots import strata

        strata.draw(out, result["design_checks"])
    with matplotlib.rc_context():
        from analysis.plots import populations

        populations.draw(out, paired)
    with matplotlib.rc_context():
        from analysis.plots import roc

        frame = deepcopy(reference["frames"]["enriched_base"])
        for c, values in frame["conditions"].items():
            values["threshold_roc"] = result["reference_metrics"]["deepseek"][
                "enriched_base"
            ][c]["threshold_roc"]
        roc.render(out, frame)
    with matplotlib.rc_context():
        from analysis.plots import agreement

        agreement.draw(out, reference["agreement"])
