import os
import joblib
import json
from scripts.get_data import get_data_from_source
from scripts.preprocess_data import preprocess_data
from scripts.train_model import build_and_train_model

def run_shortterm_pipeline(coin_name, coin_info, days, look_back=60):
    print(f"--- Börjar KORTTIDS LSTM-processen för {coin_name.upper()} ---")
    
    df = get_data_from_source(coin_name, coin_info, days)
    if df is None: return

    X, y, scaler, _ = preprocess_data(df, look_back=look_back)
    if X is None: return

    # Vi tränar på ALL tillgänglig korttidsdata, ingen test-split behövs här
    X_train, y_train = X, y
    
    print(f"Tränar KORTTIDS LSTM-modell med {X_train.shape[2]} egenskaper...")
    model_name = f"{coin_info['coingecko_id']}_model_shortterm"
    build_and_train_model(X_train, y_train, model_name)
    joblib.dump(scaler, f"models/{coin_info['coingecko_id']}_scaler_shortterm.pkl")
    print(f"--- KORTTIDS LSTM-processen är klar för {coin_name}! ---")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    with open('config.json', 'r') as f:
        config = json.load(f)
    
    days_of_data = 180 # 6 MÅNADERS DATA!

    for coin_name, coin_info in config['coins_to_track'].items():
        run_shortterm_pipeline(coin_name, coin_info, days=days_of_data)