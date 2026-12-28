import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import pickle

from pathlib import Path

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path("..")

MODEL_DIR = PROJECT_ROOT / "models" / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports" / "results"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

X_train = feature_data["X_train_processed"]
X_test = feature_data["X_test_processed"]

y_train = feature_data["y_train"]
y_test = feature_data["y_test"]

preprocessor = feature_data["preprocessor"]

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

decision_tree = DecisionTreeRegressor(
    max_depth=20,
    min_samples_split=9,
    min_samples_leaf=5,
    max_features=0.8,
    random_state=42
    
)
decision_tree.fit(X_train, y_train)

print("Decision Tree Model Training Completed!")
dt_train_predictions = decision_tree.predict(X_train)

dt_test_predictions = decision_tree.predict(X_test)

print("Decision Tree Predictions Completed!")
dt_train_r2 = r2_score(
    y_train,
    dt_train_predictions
)

dt_test_r2 = r2_score(
    y_test,
    dt_test_predictions
)

dt_mae = mean_absolute_error(
    y_test,
    dt_test_predictions
)

dt_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        dt_test_predictions
    )
)

print("Decision Tree Regression Results")
print("--------------------------------")
print("Train R2:", round(dt_train_r2, 3))
print("Test R2:", round(dt_test_r2, 3))
print("MAE (£):", round(dt_mae, 2))
print("RMSE (£):", round(dt_rmse, 2))


random_forest = RandomForestRegressor(
    n_estimators=500,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features=1.0,
    random_state=42,
    n_jobs=-1
)
random_forest.fit(X_train, y_train)

print("Random Forest Model Training Completed!")
rf_train_predictions = random_forest.predict(X_train)

rf_test_predictions = random_forest.predict(X_test)

print("Random Forest Predictions Completed!")
rf_train_r2 = r2_score(
    y_train,
    rf_train_predictions
)

rf_test_r2 = r2_score(
    y_test,
    rf_test_predictions
)

rf_mae = mean_absolute_error(
    y_test,
    rf_test_predictions
)

rf_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        rf_test_predictions
    )
)

print("Random Forest Regression Results")
print("--------------------------------")
print("Train R2:", round(rf_train_r2, 3))
print("Test R2:", round(rf_test_r2, 3))
print("MAE (£):", round(rf_mae, 2))
print("RMSE (£):", round(rf_rmse, 2))


xgboost_model = XGBRegressor(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=7,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    objective="reg:squarederror",
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1
)
xgboost_model.fit(
    X_train,
    y_train,
    verbose=False
)

print("XGBoost Model Training Completed!")

xgb_train_predictions = xgboost_model.predict(X_train)

xgb_test_predictions = xgboost_model.predict(X_test)

print("XGBoost Predictions Completed!")

xgb_train_r2 = r2_score(
    y_train,
    xgb_train_predictions
)

xgb_test_r2 = r2_score(
    y_test,
    xgb_test_predictions
)

xgb_mae = mean_absolute_error(
    y_test,
    xgb_test_predictions
)

xgb_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        xgb_test_predictions
    )
)

print("XGBoost Regression Results")
print("--------------------------")
print("Train R2:", round(xgb_train_r2, 3))
print("Test R2:", round(xgb_test_r2, 3))
print("MAE (£):", round(xgb_mae, 2))
print("RMSE (£):", round(xgb_rmse, 2))

results = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],

    "Train R²": [
        dt_train_r2,
        rf_train_r2,
        xgb_train_r2
    ],

    "Test R²": [
        dt_test_r2,
        rf_test_r2,
        xgb_test_r2
    ],

    "MAE (£)": [
        dt_mae,
        rf_mae,
        xgb_mae
    ],

    "RMSE (£)": [
        dt_rmse,
        rf_rmse,
        xgb_rmse
    ]
})

results = results.round(3)

results




with open(MODEL_DIR / "decision_tree_model.pkl", "wb") as file:
    pickle.dump(decision_tree, file)

print("Decision Tree Model Saved!")

with open(MODEL_DIR / "random_forest_model.pkl", "wb") as file:
    pickle.dump(random_forest, file)

print("Random Forest Model Saved!")

with open(MODEL_DIR / "xgboost_model.pkl", "wb") as file:
    pickle.dump(xgboost_model, file)

print("XGBoost Model Saved!")

# Save Best Model with Preprocessor
best_model_artifact = {
    "model": best_model,
    "preprocessor": preprocessor,
    "model_name": best_model_name,
    "feature_count": X_train.shape[1],
    "target": "price"
}

with open(MODEL_DIR / "best_regression_model.pkl", "wb") as file:
    pickle.dump(best_model_artifact, file)

print("Best Regression Model Saved!")


with open(MODEL_DIR / "best_regression_model.pkl", "rb") as file:
    loaded_artifact = pickle.load(file)

loaded_model = loaded_artifact["model"]
loaded_preprocessor = loaded_artifact["preprocessor"]

print("Loaded Model:", loaded_artifact["model_name"])


