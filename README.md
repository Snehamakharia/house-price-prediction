# Parisian House Price Prediction Web App

A premium, interactive web application to predict, analyze, and compare property valuations in Paris using state-of-the-art Machine Learning regression models.

---

## 🚀 Key Features

* **Multi-Model Predictions**: Get real-time estimation side-by-side from:
  * **Linear Regression** (Baseline model using chosen features)
  * **Random Forest Regressor** (Captures complex feature interactions)
  * **XGBoost Regressor** (Gradient boosted trees optimized for prediction accuracy)
* **Glassmorphic UI Design**: Sleek Dark theme styling using modern typography and card layouts.
* **Interactive Data Visualization**: Dynamic price-area trend line plot with your current property annotated on the plot.
* **Advanced Client-Side Input Validation**: Instant alerts and warnings if illogical property dimensions or years are entered.
* **Downloadable Estimates**: Download a full, detailed CSV prediction report in one click.

---

## 🛠️ Tech Stack

* **Front-End / App Framework**: Streamlit
* **Interactive Charting**: Plotly
* **Scientific Computing & Data Prep**: Pandas, NumPy, Scikit-Learn
* **Predictive ML Modeling**: XGBoost, Scikit-Learn Regressors
* **Serialization**: Pickle, JSON

---

## 📂 Project Structure

```directory
├── data/
│   └── ParisHousing.csv          # Raw Paris housing dataset (10,000 properties)
├── models/
│   ├── best_features_lr.json     # Feature config for Linear Regression
│   ├── best_features_rfr.json    # Feature config for Random Forest
│   ├── best_features_xgb.json    # Feature config for XGBoost
│   ├── columns.pkl               # Pickle file containing all feature columns
│   ├── scaler.pkl                # Trained StandardScaler object
│   ├── house_price_prediction_trained_lr_model.sav   # Trained LR model
│   ├── house_price_prediction_trained_rfr_model.sav  # Trained RFR model
│   ├── house_price_prediction_trained_xgb_model.sav  # Trained XGB model
│   └── metrics.json              # Trained models evaluation metrics
├── notebooks/
│   ├── House_Price_Prediction_Original.ipynb   # Original exploratory notebook
│   └── House_Price_Prediction_Updated.ipynb    # Updated training and feature analysis
├── src/
│   ├── app.py                    # Main Streamlit web application
│   ├── models.py                 # Predictor manager class (handles loading/scaling/prediction)
│   └── train.py                  # Model training and generation pipeline script
├── tests/
│   └── test_predictions.py       # Basic prediction test suite
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 📈 Model Performance & Evaluation

The models were evaluated on an 80/20 train/test split of the Paris Housing dataset:

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | R² Score |
| :--- | :--- | :--- | :--- |
| **Linear Regression** | € 1,508.03 | € 1,920.30 | **1.0000** |
| **Random Forest Regressor** | € 3,002.37 | € 3,762.85 | **1.0000** |
| **XGBoost Regressor** | € 10,315.41 | € 12,282.62 | **1.0000** |

---

## 💻 Local Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/Snehamakharia/house-price-prediction.git
   cd house-price-prediction
   ```

2. **Install Dependencies**
   Ensure you have Python 3.9+ installed, then run:
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the Models (Optional)**
   The models are pre-trained and saved in `models/`, but you can retrain them using:
   ```bash
   python src/train.py
   ```

4. **Run the Web Application**
   Launch the Streamlit server locally:
   ```bash
   streamlit run src/app.py
   ```
   Open your browser and navigate to `http://localhost:8501`.

---

## 🧪 Running Tests

Ensure all models are trained, and run the basic validation test suite:
```bash
python tests/test_predictions.py
```
