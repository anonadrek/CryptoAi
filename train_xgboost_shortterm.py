import xgboost as xgb
import os
import json
from scripts.get_data import get_data_from_source

def train_xgboost_shortterm_model(coin_name, coin_info, days):
    print(f"\n--- Förbereder KORTTIDS-data för XGBoost för {coin_name.upper()} ---")
    df = get_data_from_source(coin_name, coin_info, days)
    if df is None: return

    y = (df['price'].shift(-1) > df['price']).astype(int)
    X = df.drop(columns=['price', 'volume'], errors='ignore')
    
    if len(X) > len(y.dropna()):
        X = X.iloc[:-1]
        y = y.iloc[:-1]

    print(f"Startar KORTTIDS XGBoost-träning för {coin_name}...")
    
    model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False)
    # Träna på hela datasetet
    model.fit(X, y, verbose=False)
              
    os.makedirs("models", exist_ok=True)
    model.save_model(f"models/{coin_info['coingecko_id']}_xgboost_model_shortterm.json")
    print(f"KORTTIDS XGBoost-modell sparad för {coin_name}")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    with open('config.json', 'r') as f:
        config = json.load(f)

    days_of_data = 180 # 6 MÅNADERS DATA!
    
    for coin_name, coin_info in config['coins_to_track'].items():
        train_xgboost_shortterm_model(coin_name, coin_info, days=days_of_data)