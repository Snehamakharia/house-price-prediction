import os
import sys

# Ensure src directory is in Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from models import HousePricePredictor

def test_house_price_prediction():
    # Verify predictor works and successfully predicts
    predictor = HousePricePredictor(models_dir="models")
    
    # Standard dummy property matching all feature definitions
    input_data = {
        "squareMeters": 100.0,
        "numberOfRooms": 3,
        "hasYard": 1,
        "hasPool": 0,
        "floors": 2,
        "cityCode": 75001,
        "cityPartRange": 5,
        "numPrevOwners": 1,
        "made": 2010,
        "isNewBuilt": 1,
        "hasStormProtector": 1,
        "basement": 10.0,
        "attic": 15.0,
        "garage": 20.0,
        "hasStorageRoom": 1,
        "numGuestRoom": 1  # Note: The column matches 'hasGuestRoom' in scaler
    }
    
    # Wait, let's check features. The column list has 'hasGuestRoom' instead of 'numGuestRoom'!
    # Let's adjust input_data mapping.
    mapped_input = input_data.copy()
    mapped_input["hasGuestRoom"] = mapped_input.pop("numGuestRoom")
    
    pred_lr, pred_rfr, pred_xgb = predictor.predict(mapped_input)
    
    assert pred_lr > 0
    assert pred_rfr > 0
    assert pred_xgb > 0
    
    print(f"Tests passed! LR: {pred_lr}, RFR: {pred_rfr}, XGB: {pred_xgb}")

if __name__ == "__main__":
    test_house_price_prediction()
