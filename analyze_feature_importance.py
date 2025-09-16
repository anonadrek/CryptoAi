import pandas as pd
import xgboost as xgb
import os
import json
import matplotlib.pyplot as plt

def analyze_importance():
    """
    Laddar tränade XGBoost-modeller, extraherar feature importance
    och skapar en visualiseringsgraf för varje modell.
    """
    try:
        with open('config.json', 'r') as f:
            config = json.load(f)
    except FileNotFoundError:
        print("Fel: config.json hittades inte. Kör träningsskripten först.")
        return

    for coin_name, coin_info in config['coins_to_track'].items():
        coingecko_id = coin_info['coingecko_id']
        model_path = f"models/{coingecko_id}_xgboost_model.json"
        
        if not os.path.exists(model_path):
            print(f"\nVarning: Ingen tränad XGBoost-modell hittades för {coin_name}. Hoppar över.")
            continue
            
        print(f"\n--- Analyserar Feature Importance för {coin_name.capitalize()} ---")
        
        # Ladda modellen
        model = xgb.XGBClassifier()
        model.load_model(model_path)
        
        # Hämta feature importance och namn
        importances = model.feature_importances_
        feature_names = model.feature_names_in_
        
        # Skapa en DataFrame för enkel sortering och visualisering
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        
        print("Topp 5 viktigaste faktorerna:")
        print(importance_df.head(5))
        
        # Skapa grafen
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Vi visar de 15 viktigaste faktorerna
        top_features = importance_df.head(15)
        
        ax.barh(top_features['Feature'], top_features['Importance'], color='skyblue')
        ax.invert_yaxis() # Visa den viktigaste överst
        ax.set_title(f'Viktigaste Faktorer för XGBoost-modellen ({coin_name.capitalize()})', fontsize=16)
        ax.set_xlabel('Relativ Viktighet (Importance)', fontsize=12)
        plt.tight_layout()
        
        output_filename = f'importance_{coin_name}.png'
        plt.savefig(output_filename)
        print(f"Grafen har sparats som '{output_filename}'")

if __name__ == "__main__":
    analyze_importance()