import pandas as pd
from datetime import date

def style_signal(signal):
    """Ger färg och stil baserat på signalens styrka."""
    signal_str = str(signal)
    if "STARK KÖP" in signal_str:
        return 'background-color: #2E7D32; color: white; font-weight: bold;'
    elif "STARK SÄLJ" in signal_str:
        return 'background-color: #C62828; color: white; font-weight: bold;'
    elif "SVAG KÖP" in signal_str:
        return 'background-color: #66BB6A; color: black;'
    elif "SVAG SÄLJ" in signal_str:
        return 'background-color: #EF5350; color: black;'
    else:
        return 'background-color: #757575; color: white;'

def generate_html_report():
    """
    Läser den senaste dagens prediktioner från loggen och skapar en snygg HTML-rapport.
    """
    LOG_FILE = 'ensemble_predictions_log.csv'
    REPORT_FILE = 'daily_report.html'
    
    print(f"Genererar HTML-rapport från '{LOG_FILE}'...")

    try:
        log_df = pd.read_csv(LOG_FILE, parse_dates=['prediction_date'], encoding='latin1')
    except FileNotFoundError:
        print(f"Fel: Loggfilen '{LOG_FILE}' hittades inte. Kör 'run_daily_ensemble.py' först.")
        return
        
    if log_df.empty:
        print("Loggfilen är tom.")
        return

    # Filtrera för att bara visa dagens körning
    today_str = date.today().strftime('%Y-%m-%d')
    today_df = log_df[log_df['prediction_date'] == today_str].copy()

    if today_df.empty:
        print("Inga prediktioner för idag hittades i loggen.")
        return

    # Välj och döp om de viktigaste kolumnerna för rapporten
    report_df = today_df[[
        'coin_id', 'final_signal', 'recommended_action', 'current_price',
        'lstm_prediction_pct', 'xgboost_prob_pct'
    ]].rename(columns={
        'coin_id': 'Valuta',
        'final_signal': 'Signal',
        'recommended_action': 'Rekommenderad Åtgärd',
        'current_price': 'Stängningspris',
        'lstm_prediction_pct': 'LSTM Prognos (%)',
        'xgboost_prob_pct': 'XGBoost Uppsida (%)'
    })

    # Formatera siffrorna snyggt
    report_df['Stängningspris'] = report_df['Stängningspris'].map('${:,.2f}'.format)
    report_df['LSTM Prognos (%)'] = report_df['LSTM Prognos (%)'].map('{:.1f}%'.format)
    report_df['XGBoost Uppsida (%)'] = report_df['XGBoost Uppsida (%)'].map('{:.1f}%'.format)

    # Applicera färgkodning på "Signal"-kolumnen
    styled_df = report_df.style.applymap(style_signal, subset=['Signal'])
    
    # Konvertera den stylade tabellen till HTML
    html_table = styled_df.to_html(index=False)
    
    # Skapa den fullständiga HTML-sidan
    html_content = f"""
    <html>
    <head>
        <title>AI Crypto Rapport - {today_str}</title>
        <style>
            body {{ font-family: Arial, sans-serif; background-color: #f4f4f4; margin: 20px; }}
            h1 {{ color: #333; }}
            table {{ border-collapse: collapse; width: 80%; margin: 20px auto; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #4CAF50; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
            tr:hover {{ background-color: #ddd; }}
        </style>
    </head>
    <body>
        <h1>AI Crypto Rapport för {today_str}</h1>
        {html_table}
    </body>
    </html>
    """

    # Spara HTML-innehållet till en fil
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    print(f"Rapporten har sparats som '{REPORT_FILE}'. Öppna den i din webbläsare!")

if __name__ == "__main__":
    generate_html_report()