import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import joblib
import os

from scripts.get_data import get_data_from_source
from scripts.preprocess_data import preprocess_data
from scripts.train_model import build_and_train_model

def run_backtest(coin_id, days_to_backtest=365, train_split_percentage=0.75, look_back=60):
    """
    Utför ett komplett backtest med en anpassningsbar look_back-period.
    """
    print(f"\n--- Startar backtest för {coin_id.capitalize()} (Look_back: {look_back} dagar) ---")

    print("Steg 1: Hämtar och förbereder data...")
    df = get_data_from_source('coingecko', coin_id, days_to_backtest)
    if df is None: return
        
    X, y, scaler, _ = preprocess_data(df, look_back=look_back)
    if X is None: return

    split_index = int(len(X) * train_split_percentage)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    
    # Justera startdatum för testperioden baserat på look_back
    test_dates = df.index[split_index + look_back:]

    print(f"Tränar på {len(X_train)} dagar, testar på {len(X_test)} dagar.")

    print("Steg 2: Tränar en historisk modell...")
    model_name = f"backtest_{coin_id}_lookback{look_back}_model"
    model = build_and_train_model(X_train, y_train, model_name)

    print("Steg 3: Genererar förutsägelser för testperioden...")
    predictions_scaled = model.predict(X_test)
    
    dummy_array = np.zeros((len(predictions_scaled), X.shape[2]))
    dummy_array[:, 0] = predictions_scaled.flatten()
    predictions = scaler.inverse_transform(dummy_array)[:, 0]

    print("Steg 4: Skapar och sparar resultatgraf...")
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, ax = plt.subplots(figsize=(15, 8))
    
    ax.plot(df.index, df['price'], label='Faktiskt Pris (Hela perioden)', color='gray', alpha=0.5)
    ax.plot(test_dates, df.index[split_index + look_back:].map(df['price']), label='Faktiskt Pris (Testperiod)', color='cyan', linewidth=2)
    ax.plot(test_dates, predictions, label=f'AI Förutsägelser (Look_back: {look_back})', color='magenta', linestyle='--', marker='o', markersize=4)

    ax.set_title(f'Backtest Resultat för {coin_id.capitalize()} (Look_back: {look_back} dagar)', fontsize=18)
    ax.set_ylabel('Pris (USD)', fontsize=12)
    ax.set_xlabel('Datum', fontsize=12)
    ax.legend(fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Spara filen med ett unikt namn
    output_filename = f'backtest_{coin_id}_lookback{look_back}.png'
    plt.savefig(output_filename)
    print(f"Backtest-grafen har sparats som '{output_filename}'")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # Kör vårt nya experiment med ett kortare minne (30 dagar)
    run_backtest('solana', look_back=30)
    run_backtest('chainlink', look_back=30)