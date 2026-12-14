"""Flask backend.  Run:  python app.py  ->  http://127.0.0.1:5000"""
import itertools, json, math
import joblib, numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory

app = Flask(__name__, static_folder="static")
store = joblib.load("model/models.joblib")
PIPES, BG = store["pipes"], store["background"]
META = json.load(open("model/metrics.json"))
FEATURES = META["features"]

def build_row(d):
    row = {}
    for f in FEATURES:
        if f in META["options"]:
            if d.get(f) not in META["options"][f]:
                raise ValueError(f"Invalid {f}")
            row[f] = d[f]
        else:
            lo, hi = META["ranges"][f]
            v = float(d[f])
            if not (lo <= v <= hi):
                raise ValueError(f"{f} must be between {lo} and {hi}")
            row[f] = v
    return pd.DataFrame([row])[FEATURES]

def shapley(pipe, x):
    """Exact interventional Shapley values for the 8 raw features.
    Features outside a coalition are filled with values from background houses;
    phi_i = how many rupees this feature moved the prediction away from the average."""
    n = len(FEATURES)
    subsets = list(itertools.product([0, 1], repeat=n))
    frames = []
    for mask in subsets:
        b = BG.copy()
        for i, f in enumerate(FEATURES):
            if mask[i]:
                b[f] = x.iloc[0][f]
        frames.append(b)
    preds = pipe.predict(pd.concat(frames, ignore_index=True)).reshape(len(subsets), len(BG)).mean(axis=1)
    v = {m: preds[k] for k, m in enumerate(subsets)}
    fact = [math.factorial(k) for k in range(n + 1)]
    phi = np.zeros(n)
    for i in range(n):
        for m in subsets:
            if m[i] == 0:
                s = sum(m)
                m2 = list(m); m2[i] = 1
                w = fact[s] * fact[n - s - 1] / fact[n]
                phi[i] += w * (v[tuple(m2)] - v[m])
    return float(v[tuple([0] * n)]), phi

def describe(f, val, phi, name):
    d = "raised" if phi >= 0 else "lowered"
    return f"{f} = {val} {d} the estimate by {abs(phi):,.0f}"

@app.get("/")
def index():
    return send_from_directory("static", "index.html")

@app.get("/api/meta")
def meta():
    return jsonify(META)

@app.post("/api/predict")
def predict():
    try:
        x = build_row(request.get_json(force=True))
    except (ValueError, KeyError, TypeError) as e:
        return jsonify(error=str(e)), 400
    all_preds = {n: float(p.predict(x)[0]) for n, p in PIPES.items()}
    chosen = request.get_json(force=True).get("model") or META["best_model"]
    if chosen not in PIPES:
        return jsonify(error="Unknown model"), 400
    base, phi = shapley(PIPES[chosen], x)
    contrib = sorted(
        [{"feature": f, "value": x.iloc[0][f].item() if hasattr(x.iloc[0][f], "item") else x.iloc[0][f],
          "impact": float(p), "text": describe(f, x.iloc[0][f], p, chosen)} for f, p in zip(FEATURES, phi)],
        key=lambda c: -abs(c["impact"]))
    return jsonify(model=chosen, prediction=all_preds[chosen], all_predictions=all_preds,
                   base_value=base, contributions=contrib,
                   reliable=not META["signal_warning"])

if __name__ == "__main__":
    app.run(debug=False, port=5000)
