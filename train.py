"""Train and compare 4 regression models on the house price data.
Run:  python train.py     -> creates model/models.joblib and model/metrics.json
"""
import json, os
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

SEED = 42
NUM = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]
CAT = ["Location", "Condition", "Garage"]
FEATURES = NUM + CAT

df = pd.read_csv("data/house_data.csv").drop(columns=["Id"])
X, y = df[FEATURES], df["Price"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

def prep():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])

models = {
    "Linear Regression": LinearRegression(),
    "Lasso Regression": Lasso(alpha=1000.0, max_iter=20000),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=SEED),
}

pipes, metrics = {}, {}
kf = KFold(5, shuffle=True, random_state=SEED)
base_pred = np.full(len(y_te), y_tr.mean())
baseline = {"R2": r2_score(y_te, base_pred), "MAE": mean_absolute_error(y_te, base_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_te, base_pred)))}

for name, est in models.items():
    pipe = Pipeline([("prep", prep()), ("model", est)]).fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    cv = cross_val_score(Pipeline([("prep", prep()), ("model", est)]), X, y, cv=kf, scoring="r2")
    pi = permutation_importance(pipe, X_te, y_te, n_repeats=15, random_state=SEED, scoring="r2")
    metrics[name] = {
        "R2": r2_score(y_te, pred), "MAE": mean_absolute_error(y_te, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, pred))),
        "Train_R2": r2_score(y_tr, pipe.predict(X_tr)),
        "CV_R2_mean": float(cv.mean()), "CV_R2_std": float(cv.std()),
        "perm_importance": {f: float(v) for f, v in zip(FEATURES, pi.importances_mean)},
    }
    pipes[name] = pipe
    print(f"{name:18s} test R2={metrics[name]['R2']:+.3f}  MAE={metrics[name]['MAE']:,.0f}  CV R2={cv.mean():+.3f}")

best = max(metrics, key=lambda n: metrics[n]["CV_R2_mean"])
meta = {
    "best_model": best, "baseline": baseline, "metrics": metrics,
    "n_rows": len(df), "n_train": len(X_tr), "n_test": len(X_te),
    "features": FEATURES,
    "options": {c: sorted(df[c].unique().tolist()) for c in CAT},
    "ranges": {c: [int(df[c].min()), int(df[c].max())] for c in NUM},
    "price_range": [int(y.min()), int(y.max())],
    "price_mean": float(y.mean()),
    "signal_warning": bool(max(m["CV_R2_mean"] for m in metrics.values()) < 0.05),
}
os.makedirs("model", exist_ok=True)
# background sample for Shapley explanations + mean price
joblib.dump({"pipes": pipes, "background": X_tr.sample(40, random_state=SEED).reset_index(drop=True)}, "model/models.joblib")
json.dump(meta, open("model/metrics.json", "w"), indent=2)
print("Best by CV R2:", best)
