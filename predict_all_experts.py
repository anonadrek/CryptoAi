import os
import joblib
import json
from tensorflow.keras.models import load_model
import xgboost as xgb

# Importera din existerande prediktionsfunktion
from run_daily_ensemble import run_ensemble_prediction

def load_models(config, suffix=""):
    """Hjälpfunktion för att ladda en uppsättning modeller."""
    models = {}
    for coin_name, coin_info in config['coins_to_track'].items():
        coingecko_id = coin_info['coingecko_id']
        try:
            models[coin_name] = {
                'coingecko_id': coingecko_id,
                'threshold': coin_info.get('threshold', 0.02),
                'lstm': load_model(f"models/{coingecko_id}_model{suffix}.h5"),
                'scaler': joblib.load(f"models/{coingecko_id}_scaler{suffix}.pkl"),
                'xgb': xgb.XGBClassifier()
            }
            models[coin_name]['xgb'].load_model(f"models/{coingecko_id}_xgboost_model{suffix}.json")
        except Exception as e:
            print(f"Varning: Kunde inte ladda {suffix or 'veteran'}-modell för {coin_name}. Kör träningsskripten. Fel: {e}")
    return models

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    with open('config.json', 'r') as f:
        config = json.load(f)

    print("\n" + "="*50)
    print(" LADDAR MODELLER...")
    print("="*50)
    
    veteran_models = load_models(config)
    recruit_models = load_models(config, suffix="_shortterm")
    
    all_results = []
    
    for coin_name, coin_info in config['coins_to_track'].items():
        if coin_name not in veteran_models or coin_name not in recruit_models:
            continue

        print("\n" + "="*50)
        print(f" ANALYS FÖR {coin_name.upper()}")
        print("="*50)

        print("\n--- VETERANERNAS ANALYS (5 ÅRS ERFARENHET) ---")
        vet_result = run_ensemble_prediction(
            coin_name, 
            veteran_models[coin_name],
        )
        
        print("\n--- REKRYTERNAS ANALYS (6 MÅNADERS ERFARENHET) ---")
        rec_result = run_ensemble_prediction(
            coin_name, 
            recruit_models[coin_name],
        )