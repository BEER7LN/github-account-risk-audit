from copy import deepcopy

import matplotlib

matplotlib.use("Agg")


def render(out, result, reference):
    out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context():
        from analysis.plots import composition

        composition.draw(out, result)
    with matplotlib.rc_context():
        from analysis.plots import placebo

        placebo.draw(out, result)
    with matplotlib.rc_context():
        from analysis.plots import roc

        frame = deepcopy(reference["frames"]["enriched_base"])
        for c, values in frame["conditions"].items():
            values["threshold_roc"] = result["reference_metrics"]["deepseek"][
                "enriched_base"
            ][c]["threshold_roc"]
        roc.render(out, frame)
    with matplotlib.rc_context():
        from analysis.plots import shares

        shares.draw(out, result)
    with matplotlib.rc_context():
        from analysis.plots import landscape

        landscape.draw(out, result)
    with matplotlib.rc_context():
        from analysis.plots import strata

        strata.draw(out, result["design_checks"])
    with matplotlib.rc_context():
        from analysis.plots import agreement

        agreement.draw(out, reference["agreement"])
