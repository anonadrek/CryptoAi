import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from datetime import datetime, timedelta
import os

def visualize_ensemble_performance():
    LOG_FILE = 'ensemble_predictions_log.csv'
    
    try:
        log_df = pd.read_csv(LOG_FILE, parse_dates=['prediction_date'], encoding='latin1')
    except FileNotFoundError:
        print(f"Fel: Loggfilen '{LOG_FILE}' hittades inte. Kör 'run_daily_ensemble.py' först.")
        return
        
    if log_df.empty:
        print("Loggfilen är tom. Samla in några prediktioner först.")
        return
        
    ticker_map = {'solana': 'SOL-USD', 'chainlink': 'LINK-USD'}
    coins = log_df['coin_id'].unique()
    
    for coin in coins:
        print(f"\n--- Genererar graf för {coin.capitalize()} ---")
        ticker = ticker_map.get(coin)
        if not ticker: continue
            
        coin_log = log_df[log_df['coin_id'] == coin].copy()
        coin_log['actual_price_date'] = coin_log['prediction_date'] + timedelta(days=1)
        
        min_date = coin_log['prediction_date'].min() - timedelta(days=2)
        max_date = coin_log['actual_price_date'].max() + timedelta(days=2)
        
        actual_data = yf.download(ticker, start=min_date, end=max_date, progress=False)
        if actual_data.empty: continue
            
        actual_data.index = pd.to_datetime(actual_data.index).tz_localize(None).normalize()
        
        # Hämta det faktiska priset dagen efter prediktionen
        price_lookup = actual_data['Close'].squeeze()
        coin_log['price_day_after'] = coin_log['actual_price_date'].map(price_lookup)
        
        plt.style.use('seaborn-v0_8-darkgrid')
        fig, ax = plt.subplots(figsize=(15, 8))
        
        ax.plot(actual_data.index, actual_data['Close'], label='Faktiskt Pris (Stängning)', color='cyan', linewidth=2)
        
        for idx, row in coin_log.iterrows():
            if pd.notna(row['price_day_after']):
                action_color = 'grey'
                if "KÖP" in row['final_signal']: action_color = 'green'
                elif "SÄLJ" in row['final_signal']: action_color = 'red'
                
                ax.scatter(row['prediction_date'], row['current_price'], 
                           color=action_color, s=100, edgecolor='black', zorder=5,
                           label='Signalpunkt' if idx == 0 else "")
                           
                ax.annotate(row['recommended_action'], (row['prediction_date'], row['current_price']),
                            textcoords="offset points", xytext=(0,10), ha='center', fontsize=9, weight='bold')

        ax.set_title(f'Ensemble AI Signaler vs. Verklighet för {coin.capitalize()}', fontsize=18)
        ax.set_ylabel('Pris (USD)', fontsize=12)
        ax.set_xlabel('Datum', fontsize=12)
        ax.legend(fontsize=12)
        fig.autofmt_xdate()
        plt.tight_layout()
        
        output_filename = f'ensemble_performance_{coin}.png'
        plt.savefig(output_filename)
        print(f"Grafen har sparats som '{output_filename}'")

if __name__ == "__main__":
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    visualize_ensemble_performance()