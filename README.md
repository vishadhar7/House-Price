# House Price Prediction – Flask + HTML

Compares Linear Regression, Lasso, Random Forest and Gradient Boosting, and explains each prediction with exact Shapley values.

## Run
```
pip install -r requirements.txt
python train.py      # trains + compares models -> model/
python app.py        # open http://127.0.0.1:5000
```
## Structure
- `data/house_data.csv` – your dataset
- `train.py` – preprocessing (scaling + one-hot), training, metrics (test R²/MAE/RMSE, 5-fold CV, permutation importance)
- `app.py` – Flask API: `GET /api/meta`, `POST /api/predict`
- `static/index.html` – frontend (form, prediction, explanation chart, comparison table)

## Important data finding
Price in this dataset is uniformly random and uncorrelated with every feature (all correlations ≈ 0, all models R² ≈ 0).
Models therefore cannot beat "predict the average". The app reports this honestly. Use a dataset with real signal
(e.g. Ames / California housing) and the same code will work unchanged after editing FEATURES in train.py.
