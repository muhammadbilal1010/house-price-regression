"""House Price Regression - California Housing."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

def evaluate(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"Model": name, "R2": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse, "RMSE": np.sqrt(mse)}

def compare_models(X, y):
    """Train/test split, scale where needed, compare regression models."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    models = {
        "Linear Regression": (LinearRegression(), X_train_s, X_test_s),
        "Polynomial Regression (degree 2)": (
            make_pipeline(PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), LinearRegression()), X_train, X_test),
        "Random Forest": (RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1), X_train, X_test),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.05,
                    max_depth=4, subsample=0.9, colsample_bytree=0.9,
                    random_state=42), X_train, X_test),
        "MLP Neural Network": (MLPRegressor(
            hidden_layer_sizes=(128, 64), max_iter=1000,
            random_state=42), X_train_s, X_test_s),
    }
    rows = []
    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_train)
        rows.append(evaluate(name, y_test, model.predict(Xte)))
    results = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print(results.to_markdown(index=False, floatfmt=".4f"))
    print(f"\nBest model by R2: {results.iloc[0]['Model']}")
    return results

if __name__ == "__main__":
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing(as_frame=True)
    print(f"Dataset shape: {data.data.shape}")
    print(data.frame.describe().T)
    compare_models(data.data, data.target)
