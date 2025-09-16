import os
import csv
from datetime import date
from tensorflow.keras.models import load_model
import joblib

# Importera den återanvändbara funktionen från vårt andra skript
from scripts.predict_and_filter import generate_strategic_signal

def run_prediction_logger():
    """
    Kör prediktionen för varje modell och loggar resultatet till en CSV-fil.
    """
    LOG_FILE = 'predictions_log.csv'
    
    # Ladda in modellerna en gång
    print("Laddar in AI-modeller...")
    # Ignorera TensorFlow-varningar som kan vara störande
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    solana_model = load_model("models/solana_model.h5")
    solana_scaler = joblib.load("models/solana_scaler.pkl")
    chainlink_model = load_model("models/chainlink_model.h5")
    chainlink_scaler = joblib.load("models/chainlink_scaler.pkl")
    
    # Lista över mynt att förutsäga med deras anpassade trösklar
    coins_to_predict = [
        {'id': 'solana', 'model': solana_model, 'scaler': solana_scaler, 'threshold': 0.05},
        {'id': 'chainlink', 'model': chainlink_model, 'scaler': chainlink_scaler, 'threshold': 0.05}
    ]
    
    new_log_entries = []
    for coin in coins_to_predict:
        result = generate_strategic_signal(coin['id'], coin['model'], coin['scaler'], coin['threshold'])
        if result:
            new_log_entries.append(result)
            
    # Skriv resultaten till loggfilen
    if not new_log_entries:
        print("Inga nya prediktioner att logga.")
        return

    file_exists = os.path.isfile(LOG_FILE)
    
    with open(LOG_FILE, 'a', newline='') as csvfile:
        fieldnames = ['prediction_date', 'coin_id', 'current_price', 'predicted_price', 'signal']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        if not file_exists:
            writer.writeheader()
            
        for entry in new_log_entries:
            writer.writerow(entry)
            
    print(f"\nResultaten har sparats i {LOG_FILE}")

if __name__ == "__main__":
    run_prediction_logger()