import base64
import datetime


def _img(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def build_report(filename, target, task, prof, warnings, dropped, exp, shap_paths=None):
    warn_html = "".join(f"<li>{w}</li>" for w in warnings) or "<li>None</li>"
    scores_text = " | ".join(f"{k}: {v}" for k, v in exp["test_scores"].items())
    html = f"""<html><head><meta charset="utf-8"><title>AutoML Report</title></head>
    <body style="font-family:Arial;max-width:900px;margin:auto;padding:20px">
    <h1>AutoML Report</h1>
    <p>File: <b>{filename}</b> | Target: <b>{target}</b> | Task: <b>{task}</b> |
    Generated: {datetime.date.today()}</p>
    <h2>Data summary</h2>
    <p>{prof['rows']} rows, {prof['cols']} columns, {prof['duplicates']} duplicate rows.</p>
    <p>Dropped columns: {', '.join(dropped) or 'none'}</p>
    <h2>Warnings</h2><ul>{warn_html}</ul>
    <h2>Model comparison (5-fold cross-validation)</h2>
    {exp['results'].to_html(index=False)}
    <h2>Best model: {exp['best_name']}</h2>
    <p>Hold-out test scores: {scores_text}</p>"""
    if shap_paths:
        html += f"""<h2>What drives predictions (SHAP)</h2>
        <img src="{_img(shap_paths['bar'])}" width="600">
        <img src="{_img(shap_paths['beeswarm'])}" width="600">"""
    return html + "</body></html>"