import matplotlib
matplotlib.use("Agg")          # draw plots without opening a window
import matplotlib.pyplot as plt
import pandas as pd
import shap


def shap_plots(pipe, X_test, out_prefix="reports/shap", max_rows=300):
    """Create SHAP bar and beeswarm plots for the fitted best pipeline."""
    prep = pipe.named_steps["prep"]
    model = pipe.named_steps["model"]

    sample = X_test.sample(min(max_rows, len(X_test)), random_state=42)
    Xt = pd.DataFrame(prep.transform(sample),
                      columns=prep.get_feature_names_out(),
                      index=sample.index)

    explainer = shap.Explainer(model, Xt)
    try:
        sv = explainer(Xt, check_additivity=False)   # tree models
    except TypeError:
        sv = explainer(Xt)                           # linear models

    if sv.values.ndim == 3:        # multiclass: explain the last class
        sv = sv[:, :, -1]

    paths = {}
    for kind, plot_fn in {"bar": shap.plots.bar,
                          "beeswarm": shap.plots.beeswarm}.items():
        plt.figure()
        plot_fn(sv, show=False, max_display=15)
        path = f"{out_prefix}_{kind}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=130, bbox_inches="tight")
        plt.close()
        paths[kind] = path
    return paths