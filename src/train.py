import os
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    print("Starting model training pipeline...")
    
    # Paths
    data_path = os.path.join("data", "ParisHousing.csv")
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Define features and target
    X = df.drop(columns=["price"])
    y = df["price"]
    
    features = list(X.columns)
    
    # Fit StandardScaler on all features
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=features)
    
    # Save the columns list and scaler
    with open(os.path.join(models_dir, "columns.pkl"), "wb") as f:
        pickle.dump(features, f)
    with open(os.path.join(models_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    print("Scaler and column definitions saved.")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Define feature selections matching original configuration
    features_lr = ["squareMeters", "hasYard", "hasPool", "floors", "cityPartRange", "made", "isNewBuilt", "hasStormProtector", "garage"]
    features_rfr = ["squareMeters", "floors"]
    features_xgb = ["squareMeters"]
    
    # Save feature lists as JSON
    with open(os.path.join(models_dir, "best_features_lr.json"), "w") as f:
        json.dump(features_lr, f)
    with open(os.path.join(models_dir, "best_features_rfr.json"), "w") as f:
        json.dump(features_rfr, f)
    with open(os.path.join(models_dir, "best_features_xgb.json"), "w") as f:
        json.dump(features_xgb, f)
        
    # Model 1: Linear Regression
    print("Training Linear Regression...")
    model_lr = LinearRegression()
    model_lr.fit(X_train[features_lr], y_train)
    preds_lr = model_lr.predict(X_test[features_lr])
    
    # Model 2: Random Forest Regressor
    print("Training Random Forest Regressor...")
    model_rfr = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_rfr.fit(X_train[features_rfr], y_train)
    preds_rfr = model_rfr.predict(X_test[features_rfr])
    
    # Model 3: XGBoost Regressor
    print("Training XGBoost Regressor...")
    model_xgb = XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model_xgb.fit(X_train[features_xgb], y_train)
    preds_xgb = model_xgb.predict(X_test[features_xgb])
    
    # Evaluation
    metrics = {}
    for name, y_pred in [("Linear Regression", preds_lr), ("Random Forest", preds_rfr), ("XGBoost", preds_xgb)]:
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        metrics[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        print(f"{name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")
        
    with open(os.path.join(models_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    # Save the models
    with open(os.path.join(models_dir, "house_price_prediction_trained_lr_model.sav"), "wb") as f:
        pickle.dump(model_lr, f)
    with open(os.path.join(models_dir, "house_price_prediction_trained_rfr_model.sav"), "wb") as f:
        pickle.dump(model_rfr, f)
    with open(os.path.join(models_dir, "house_price_prediction_trained_xgb_model.sav"), "wb") as f:
        pickle.dump(model_xgb, f)
        
    print("All models successfully trained and serialized to 'models/' directory.")

if __name__ == "__main__":
    main()
