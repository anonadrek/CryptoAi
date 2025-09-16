import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import json # <-- FIXEN ÄR HÄR
from datetime import date
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from scripts.get_data import get_data_from_source
from scripts.preprocess_data import preprocess_data
from scripts.train_model import build_and_train_model

def run_ensemble_backtest(coin_id, days_to_backtest=365, train_split_percentage=0.75):
    print(f"\n--- Startar ENSEMBLE backtest för {coin_id.capitalize()} ---")

    # 1. Hämta och förbered all historisk data
    print("Steg 1: Hämtar och förbereder data...")
    df = get_data_from_source(coin_id, days_to_backtest)
    if df is None: return

    # 2. Träna LSTM-modellen på träningsdatan
    X_lstm, y_lstm, scaler, feature_columns = preprocess_data(df, look_back=60)
    if X_lstm is None: return

    split_index = int(len(X_lstm) * train_split_percentage)
    X_train_lstm, X_test_lstm = X_lstm[:split_index], X_lstm[split_index:]
    y_train_lstm, _ = y_lstm[:split_index], y_lstm[split_index:]
    
    print("Steg 2a: Tränar historisk LSTM-modell...")
    lstm_model = build_and_train_model(X_train_lstm, y_train_lstm, f"backtest_{coin_id}_lstm")

    # 3. Träna XGBoost-modellen på träningsdatan
    y_xgb = (df['price'].shift(-1) > df['price']).astype(int)
    X_xgb = df.drop(columns=['price', 'volume'], errors='ignore')
    if len(X_xgb) > len(y_xgb.dropna()):
        X_xgb = X_xgb.iloc[:-1]
        y_xgb = y_xgb.iloc[:-1]

    X_train_xgb, X_test_xgb = X_xgb.iloc[:split_index], X_xgb.iloc[split_index:]
    y_train_xgb, y_test_xgb = y_xgb.iloc[:split_index], y_xgb.iloc[split_index:]
    
    print("Steg 2b: Tränar historisk XGBoost-modell...")
    xgboost_model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False)
    xgboost_model.fit(X_train_xgb, y_train_xgb, eval_set=[(X_test_xgb, y_test_xgb)], verbose=False)

    # 4. Simulera dagliga prediktioner på testdatan
    print("Steg 3: Simulerar dagliga Ensemble-prediktioner...")
    signals = []
    test_dates = df.index[split_index + 60:]

    for i in range(len(test_dates)):
        current_sequence_scaled = X_test_lstm[i]
        current_day_xgb = X_test_xgb.iloc[[i]]
        
        # Gör LSTM-prediktion
        prediction_scaled = lstm_model.predict(np.array([current_sequence_scaled]), verbose=0)
        dummy_array = np.zeros((1, len(feature_columns)))
        dummy_array[0, 0] = prediction_scaled[0, 0]
        predicted_price = scaler.inverse_transform(dummy_array)[0][0]
        actual_current_price = df['price'].loc[test_dates[i]]
        lstm_move_pct = (predicted_price / actual_current_price - 1) * 100
        
        # Gör XGBoost-prediktion
        xgb_prob_up = xgboost_model.predict_proba(current_day_xgb)[0][1]

        # Applicera Ensemble-logik
        final_signal = "HÅLL"
        if lstm_move_pct > 2.0 and xgb_prob_up > 0.55: final_signal = "KÖP"
        elif lstm_move_pct < -2.0 and xgb_prob_up < 0.45: final_signal = "SÄLJ"
        
        if final_signal != "HÅLL":
            signals.append({'date': test_dates[i], 'signal': final_signal, 'price': actual_current_price})

    # 5. Visualisera resultatet
    print("Steg 4: Skapar och sparar resultatgraf...")
    signals_df = pd.DataFrame(signals)
    
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(15, 8))
    
    ax.plot(test_dates, df['price'].loc[test_dates], label='Faktiskt Pris', color='cyan', linewidth=2)
    
    if not signals_df.empty:
        buy_signals = signals_df[signals_df['signal'] == 'KÖP']
        sell_signals = signals_df[signals_df['signal'] == 'SÄLJ']
        
        ax.scatter(buy_signals['date'], buy_signals['price'], marker='^', color='lime', s=150, label='KÖP-signal', zorder=5, edgecolor='black')
        ax.scatter(sell_signals['date'], sell_signals['price'], marker='v', color='red', s=150, label='SÄLJ-signal', zorder=5, edgecolor='black')

    ax.set_title(f'Ensemble Backtest Signaler för {coin_id.capitalize()}', fontsize=18)
    ax.set_ylabel('Pris (USD)', fontsize=12)
    ax.set_xlabel('Datum', fontsize=12)
    ax.legend(fontsize=12)
    fig.autofmt_xdate()
    plt.tight_layout()
    
    output_filename = f'backtest_ensemble_{coin_id}.png'
    plt.savefig(output_filename)
    print(f"Ensemble Backtest-graf har sparats som '{output_filename}'")


if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    for coin_name, coin_info in config['coins_to_track'].items():
        run_ensemble_backtest(coin_info['coingecko_id'])