import xgboost as xgb
import os
import json
import pandas as pd
from scripts.get_data import get_crypto_data_pro, get_traditional_market_data, add_technical_indicators

def train_xgboost_model(coin_name, coin_info, days):
    """
    Hämtar, förbereder och tränar en XGBoost-modell för en specifik kryptovaluta.
    """
    print(f"\n--- Startar XGBoost-processen för {coin_name.upper()} ---")
    
    # Steg 1: Hämta all data
    crypto_ids = {'bitcoin': 'bitcoin', coin_name: coin_info['coingecko_id']}
    all_crypto_data = get_crypto_data_pro(crypto_ids, days)
    if all_crypto_data is None: return

    primary_df = all_crypto_data[coin_name]
    btc_df = all_crypto_data['bitcoin'][['price']].rename(columns={'price': 'btc_price'})
    
    trad_tickers = ['^GSPC', '^VIX', 'DX-Y.NYB']
    market_df = get_traditional_market_data(trad_tickers, days)
    
    df = primary_df.join(btc_df, how='left').join(market_df, how='left')
    df = add_technical_indicators(df)
    df.ffill(inplace=True)
    df.dropna(inplace=True)

    if df.empty:
        print(f"Ingen data kvar för {coin_name} efter bearbetning. Avbryter.")
        return

    # Steg 2: Förbered data för XGBoost
    y = (df['price'].shift(-1) > df['price']).astype(int)
    X = df.drop(columns=['price', 'volume'], errors='ignore')
    
    if len(X) > len(y.dropna()):
        X = X.iloc[:-1]
        y = y.iloc[:-1]

    print(f"Startar XGBoost-träning för {coin_name}...")
    
    split_index = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]
    
    model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False, early_stopping_rounds=10)
              
    os.makedirs("models", exist_ok=True)
    model.save_model(f"models/{coin_info['coingecko_id']}_xgboost_model.json")
    print(f"XGBoost-modell sparad för {coin_name}")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    with open('config.json', 'r') as f:
        config = json.load(f)

    days_of_data = 365 * 5
    
    for coin_name, coin_info in config['coins_to_track'].items():
        train_xgboost_model(coin_name, coin_info, days=days_of_data)