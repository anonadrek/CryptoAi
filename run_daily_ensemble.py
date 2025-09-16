import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import csv
from datetime import date
from tensorflow.keras.models import load_model
import requests
import json

from scripts.get_data import get_data_from_source
from scripts.preprocess_data import prepare_data_for_xgboost

# Kalibreringsfaktorer
CALIBRATION_FACTOR_DOWNSIDE = 0.5 
CALIBRATION_FACTOR_UPSIDE = 0.9

def get_live_price(coin_id):
    """Hämtar det exakta live-priset från CoinGecko."""
    try:
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        return response.json()[coin_id]['usd']
    except Exception as e:
        print(f"  Varning: Kunde inte hämta live-pris. {e}")
        return None

def run_ensemble_prediction(coin_name, df_latest, models):
    """
    Kör hela prediktionskedjan för en valuta och returnerar resultatet.
    Tar emot df_latest som ett argument istället för att hämta den själv.
    """
    coin_info = models
    print(f"\n--- Startar Ensemble-analys för {coin_name.capitalize()} ---")

    latest_closing_price = df_latest['price'].iloc[-1]
    live_price = get_live_price(coin_info['coingecko_id'])
    
    # LSTM Prediktion
    lstm_scaler = models['scaler']
    lstm_model = models['lstm']
    df_lstm_prep = df_latest.copy()
    df_lstm_prep['weekday'] = df_lstm_prep.index.weekday
    df_lstm_prep = pd.get_dummies(df_lstm_prep, columns=['weekday'], prefix='day', drop_first=False)
    trained_features = lstm_scaler.feature_names_in_
    for col in trained_features:
        if col not in df_lstm_prep.columns: df_lstm_prep[col] = 0.0
    df_lstm_prep = df_lstm_prep[trained_features]
    df_lstm_prep = df_lstm_prep.ffill().bfill()
    last_sequence_raw = df_lstm_prep.tail(60).values
    last_sequence_scaled = lstm_scaler.transform(last_sequence_raw)
    prediction_scaled = lstm_model.predict(np.array([last_sequence_scaled]), verbose=0)
    dummy_array = np.zeros((1, len(trained_features)))
    dummy_array[0, 0] = prediction_scaled[0, 0]
    predicted_price_raw = lstm_scaler.inverse_transform(dummy_array)[0, 0]
    
    # Kalibrering
    predicted_move = predicted_price_raw - latest_closing_price
    calibrated_move = predicted_move * (CALIBRATION_FACTOR_DOWNSIDE if predicted_move < 0 else CALIBRATION_FACTOR_UPSIDE)
    calibrated_price = latest_closing_price + calibrated_move
    lstm_move_pct = (calibrated_price / latest_closing_price - 1) * 100
    
    # XGBoost Prediktion
    xgboost_model = models['xgb']
    X_xgb_today = df_latest.tail(1)
    xgb_trained_features = xgboost_model.feature_names_in_
    X_xgb_today = X_xgb_today.reindex(columns=xgb_trained_features, fill_value=0)
    xgb_prediction_prob = xgboost_model.predict_proba(X_xgb_today)[0][1]

    # Presentation
    print(f"Senaste Stängningspris (Används för analys): ${latest_closing_price:.2f}")
    if live_price: print(f"Live-pris just nu: ${live_price:.2f}")
    print(f"\nLSTM (Rå): ${predicted_price_raw:.2f} ({(predicted_price_raw/latest_closing_price-1)*100:.1f}%)")
    print(f"LSTM (Kalibrerad): ${calibrated_price:.2f} ({lstm_move_pct:.1f}%)")
    print(f"XGBoost (Sannolikhet för uppgång): {xgb_prediction_prob*100:.1f}%")

    # Ensemble-logik
    threshold = coin_info.get('threshold', 0.02)
    final_signal = "HÅLL"
    if lstm_move_pct > (threshold * 100) and xgb_prediction_prob > 0.55: final_signal = "STARK KÖP"
    elif lstm_move_pct < -(threshold * 100) and xgb_prediction_prob < 0.45: final_signal = "STARK SÄLJ"
    
    recommended_action = "Avvakta / Gör Ingenting"
    if "KÖP" in final_signal: recommended_action = "Gå LÅNG (Go LONG)"
    elif "SÄLJ" in final_signal: recommended_action = "Gå KORT (Go SHORT)"

    print(f"\nSlutgiltig Ensemble-signal: {final_signal}")
    print(f"Rekommenderad Åtgärd: {recommended_action}")
    
    return { "prediction_date": date.today().strftime('%Y-%m-%d'), "coin_id": coin_name, "current_price": latest_closing_price,
        "live_price_at_prediction": live_price, "lstm_prediction_pct": lstm_move_pct, 
        "xgboost_prob_pct": xgb_prediction_prob * 100, "final_signal": final_signal, 
        "recommended_action": recommended_action }

def log_results(results):
    LOG_FILE = 'ensemble_predictions_log.csv'
    if not results: return
    today_str = date.today().strftime('%Y-%m-%d')
    if os.path.isfile(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE)
        log_df = log_df[log_df['prediction_date'] != today_str]
    else:
        log_df = pd.DataFrame()
    new_results_df = pd.DataFrame(results)
    updated_log_df = pd.concat([log_df, new_results_df], ignore_index=True)
    updated_log_df.to_csv(LOG_FILE, index=False)
    print(f"\nResultaten har uppdaterats i {LOG_FILE}")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    with open('config.json', 'r') as f:
        config = json.load(f)

    print("Laddar in alla AI-modeller...")
    models = {}
    for coin_name, coin_info in config['coins_to_track'].items():
        coingecko_id = coin_info['coingecko_id']
        try:
            models[coin_name] = {
                'coingecko_id': coingecko_id,
                'threshold': coin_info.get('threshold', 0.02),
                'lstm': load_model(f"models/{coingecko_id}_model.h5"),
                'scaler': joblib.load(f"models/{coingecko_id}_scaler.pkl"),
                'xgb': xgb.XGBClassifier()
            }
            models[coin_name]['xgb'].load_model(f"models/{coingecko_id}_xgboost_model.json")
        except Exception as e:
            print(f"Varning: Kunde inte ladda modell för {coin_name}.")

    all_results = []
    for coin_name, model_pack in models.items():
        if 'lstm' not in model_pack: continue
            
        print(f"\n{'='*20}\n HÄMTAR DATA EN GÅNG FÖR {coin_name.upper()} \n{'='*20}")
        df_latest = get_data_from_source(coin_name, model_pack, 180)
        
        if df_latest is not None and len(df_latest) >= 60:
            result = run_ensemble_prediction(coin_name, df_latest, model_pack)
            all_results.append(result)
        else:
            print(f"Hoppar över prediktion för {coin_name} på grund av otillräcklig data.")
            
    log_results([res for res in all_results if res is not None])