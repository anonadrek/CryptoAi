import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
from datetime import date
from tensorflow.keras.models import load_model

from scripts.get_data import get_data_from_source
from scripts.preprocess_data import preprocess_data
try:
    from train_xgboost import prepare_data_for_xgboost
except ImportError:
    print("Kunde inte importera 'prepare_data_for_xgboost'. Se till att 'train_xgboost.py' ligger i rotmappen.")
    exit()


def run_ensemble_prediction(coin_id, lstm_model, lstm_scaler, xgboost_model):
    """
    Hämtar data, får en prediktion från varje modell, och ger en slutgiltig
    rekommenderad åtgärd.
    """
    print(f"\n--- Startar Ensemble-prediktion för {coin_id.capitalize()} ---")
    
    df_latest = get_data_from_source('coingecko', coin_id, 180)
    if df_latest is None: return

    # --- Prediktion från Specialist 1: Tidsanalytikern (LSTM) ---
    X_lstm, _, _, feature_columns = preprocess_data(df_latest, look_back=60)
    if X_lstm is None: 
        print("Kunde inte förbereda data för LSTM.")
        return
        
    last_sequence_scaled = X_lstm[-1]
    prediction_scaled = lstm_model.predict(np.array([last_sequence_scaled]), verbose=0)
    dummy_array = np.zeros((1, len(feature_columns)))
    dummy_array[0, 0] = prediction_scaled[0, 0]
    lstm_predicted_price = lstm_scaler.inverse_transform(dummy_array)[0, 0]
    current_price = df_latest['price'].iloc[-1]
    lstm_move_pct = (lstm_predicted_price / current_price - 1) * 100
    print(f"LSTM (Tidsanalytikern) förutspår en prisrörelse på: {lstm_move_pct:.2f}%")

    # --- Prediktion från Specialist 2: Sambandsanalytikern (XGBoost) ---
    # --- KORRIGERAD RAD: Vi förväntar oss bara två värden tillbaka ---
    X_xgb_latest, _ = prepare_data_for_xgboost(coin_id, days=180)
    if X_xgb_latest is None:
        print("Kunde inte förbereda data för XGBoost.")
        return
        
    X_xgb_today = X_xgb_latest.tail(1)
    xgb_prediction_prob = xgboost_model.predict_proba(X_xgb_today)[0][1]
    print(f"XGBoost (Sambandsanalytikern) uppskattar sannolikheten för uppgång till: {xgb_prediction_prob*100:.2f}%")

    # --- Mötesrummet: Väg samman resultaten ---
    final_signal = "HÅLL"
    if lstm_move_pct > 2.0 and xgb_prediction_prob > 0.55:
        final_signal = "STARK KÖP (Båda är överens)"
    elif lstm_move_pct < -2.0 and xgb_prediction_prob < 0.45:
        final_signal = "STARK SÄLJ (Båda är överens)"
    elif lstm_move_pct > 2.0:
        final_signal = "SVAG KÖP (Endast LSTM)"
    elif lstm_move_pct < -2.0:
        final_signal = "SVAG SÄLJ (Endast LSTM)"

    # --- Översätt signalen till en konkret åtgärd ---
    recommended_action = "Avvakta / Gör Ingenting"
    if "KÖP" in final_signal:
        recommended_action = "Gå LÅNG (Go LONG)"
    elif "SÄLJ" in final_signal:
        recommended_action = "Gå KORT (Go SHORT)"

    print(f"\nSlutgiltig Ensemble-signal: {final_signal}")
    print(f"Rekommenderad Åtgärd: {recommended_action}")


if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # Ladda in Specialist 1 (LSTM)
    solana_lstm = load_model("models/solana_model.h5")
    solana_scaler = joblib.load("models/solana_scaler.pkl")
    chainlink_lstm = load_model("models/chainlink_model.h5")
    chainlink_scaler = joblib.load("models/chainlink_scaler.pkl")

    # Ladda in Specialist 2 (XGBoost)
    solana_xgb = xgb.XGBClassifier()
    solana_xgb.load_model("models/solana_xgboost_model.json")
    chainlink_xgb = xgb.XGBClassifier()
    chainlink_xgb.load_model("models/chainlink_xgboost_model.json")
    
    run_ensemble_prediction('solana', solana_lstm, solana_scaler, solana_xgb)
    run_ensemble_prediction('chainlink', chainlink_lstm, chainlink_scaler, chainlink_xgb)