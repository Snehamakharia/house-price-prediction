import os
import json
import pickle
import pandas as pd

class HousePricePredictor:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.all_features = None
        self.scaler = None
        self.best_features_lr = None
        self.best_features_rfr = None
        self.best_features_xgb = None
        self.model_lr = None
        self.model_rfr = None
        self.model_xgb = None
        self.load_resources()

    def load_resources(self):
        # Load columns
        columns_path = os.path.join(self.models_dir, "columns.pkl")
        with open(columns_path, 'rb') as f:
            self.all_features = pickle.load(f)

        # Load scaler
        scaler_path = os.path.join(self.models_dir, "scaler.pkl")
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        # Load best features lists
        with open(os.path.join(self.models_dir, "best_features_lr.json"), 'r') as f:
            self.best_features_lr = json.load(f)
        with open(os.path.join(self.models_dir, "best_features_rfr.json"), 'r') as f:
            self.best_features_rfr = json.load(f)
        with open(os.path.join(self.models_dir, "best_features_xgb.json"), 'r') as f:
            self.best_features_xgb = json.load(f)

        # Load models
        with open(os.path.join(self.models_dir, "house_price_prediction_trained_lr_model.sav"), 'rb') as f:
            self.model_lr = pickle.load(f)
        with open(os.path.join(self.models_dir, "house_price_prediction_trained_rfr_model.sav"), 'rb') as f:
            self.model_rfr = pickle.load(f)
        with open(os.path.join(self.models_dir, "house_price_prediction_trained_xgb_model.sav"), 'rb') as f:
            self.model_xgb = pickle.load(f)

    def predict(self, input_dict):
        """
        Takes input_dict containing all features in self.all_features,
        scales it, extracts relevant features for each model, and runs prediction.
        Returns:
            pred_lr, pred_rfr, pred_xgb
        """
        # Create dataframe in the correct columns order
        df = pd.DataFrame([input_dict], columns=self.all_features)
        
        # Scale the features
        df_scaled = pd.DataFrame(self.scaler.transform(df[self.all_features]), columns=self.all_features)
        
        # Extract features for each model
        df_lr = df_scaled[self.best_features_lr]
        df_rfr = df_scaled[self.best_features_rfr]
        df_xgb = df_scaled[self.best_features_xgb]
        
        # Predict
        pred_lr = self.model_lr.predict(df_lr)[0]
        pred_rfr = self.model_rfr.predict(df_rfr)[0]
        pred_xgb = self.model_xgb.predict(df_xgb)[0]
        
        return pred_lr, pred_rfr, pred_xgb
