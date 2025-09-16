import os
import joblib
import json
import pandas as pd
from scripts.get_data import get_crypto_data_pro, get_traditional_market_data, add_technical_indicators
from scripts.preprocess_data import preprocess_data
from scripts.train_model import build_and_train_model

def run_pipeline(coin_name, coin_info, days, look_back=60):
    print(f"--- Starting process for {coin_name.upper()} ({days} days) ---")
    
    # Fetch all data
    crypto_ids = {'bitcoin': 'bitcoin', coin_name: coin_info['coingecko_id']}
    all_crypto_data = get_crypto_data_pro(crypto_ids, days)
    if all_crypto_data is None: return

    primary_df = all_crypto_data[coin_name]
    btc_df = all_crypto_data['bitcoin'][['price']].rename(columns={'price': 'btc_price'})
    
    trad_tickers = ['^GSPC', '^VIX', 'DX-Y.NYB']
    market_df = get_traditional_market_data(trad_tickers, days)
    
    # Combine everything
    combined_df = primary_df.join(btc_df, how='left').join(market_df, how='left')
    final_df = add_technical_indicators(combined_df)
    final_df.ffill(inplace=True)
    
    X, y, scaler, _ = preprocess_data(final_df, look_back=look_back)
    if X is None:
        print(f"Could not process data for {coin_name}. Aborting.")
        return

    train_size = int(len(X) * 0.8)
    X_train, y_train = X[:train_size], y[:train_size]
    
    model_name = f"{coin_info['coingecko_id']}_model"
    build_and_train_model(X_train, y_train, model_name)
    joblib.dump(scaler, f"models/{coin_info['coingecko_id']}_scaler.pkl")
    print(f"--- Process for {coin_name} is complete! ---")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    days_of_data = 365 * 5 # 5 years of data!

    for coin_name, coin_info in config['coins_to_track'].items():
        run_pipeline(coin_name, coin_info, days=days_of_data)