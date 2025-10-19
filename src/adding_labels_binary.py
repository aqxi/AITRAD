import argparse
import os
import numpy as np
import pandas as pd

def build_labels_binary(
    csv_path: str,
    out_path: str,
    horizon: int = 1,
    rsi_rescale_if_unit=True
):
    # 1) Vérifier que le fichier existe
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ Le fichier {csv_path} n'existe pas!")
    
    print(f"📂 Lecture de {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"   Lignes initiales: {len(df):,}")
    
    # 2) Harmoniser types numériques
    num_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'ATR', 'RSI', 'Average', 'MA40', 'MA80', 'MA160',
        # MACD
        'MACD', 'MACD_signal', 'MACD_diff',
        # Bollinger Bands
        'BB_high', 'BB_mid', 'BB_low', 'BB_width', 'BB_pband',
        # Stochastic
        'Stoch_K', 'Stoch_D',
        # RSI multi-périodes
        'RSI_7', 'RSI_21',
        # Rate of Change
        'ROC_10', 'ROC_20',
        # Williams %R
        'Williams_R',
        # Money Flow Index
        'MFI',
        # On-Balance Volume
        'OBV',
        # ADX
        'ADX',
        # CCI
        'CCI',
        # EMA
        'EMA_12', 'EMA_26',
        # Momentum
        'Momentum',
        # Divergences
        'Close_MA40_diff', 'Close_MA80_diff',
        # Volatility
        'High_Low_Pct',
        # Candlestick Patterns
        'Body', 'Body_Pct',
        'Upper_Shadow', 'Lower_Shadow',
        'Upper_Shadow_Pct', 'Lower_Shadow_Pct',
        'Candle_Direction',
        'Is_Doji', 'Is_Hammer', 'Is_Shooting_Star', 'Is_Marubozu',
        'Bullish_Engulfing', 'Bearish_Engulfing',
        'Consecutive_Up', 'Consecutive_Down',
        'Gap', 'Gap_Pct', 'Body_Range_Ratio'
    ]
    existing = [c for c in num_cols if c in df.columns]
    
    if not existing:
        raise ValueError(f"❌ Aucune colonne numérique trouvée parmi {num_cols}")
    
    print(f"📊 Colonnes trouvées: {existing}")
    df[existing] = df[existing].apply(pd.to_numeric, errors='coerce')

    # 3) (Option) Remettre le RSI sur 0-100 si on détecte qu'il est sur 0-1
    if rsi_rescale_if_unit and 'RSI' in df.columns:
        rsi_max = df['RSI'].max(skipna=True)
        if pd.notna(rsi_max) and rsi_max <= 1.2:
            print("⚙️  Rescaling RSI: [0,1] → [0,100]")
            df['RSI'] = df['RSI'] * 100.0

    # 4) Label BINAIRE: 0=Down, 1=Up (pas de Hold)
    print(f"🎯 Création des labels BINAIRES avec horizon H={horizon}...")
    df['future_close'] = df['Close'].shift(-horizon)
    df['future_ret'] = (df['future_close'] - df['Close']) / df['Close']
    
    # Target: 0=Down (baisse ou neutre), 1=Up (hausse)
    df['Target'] = (df['future_ret'] > 0).astype(int)
    
    print(f"   Mode: Binaire (0=Down, 1=Up)")

    # 5) Nettoyage
    print("🧹 Nettoyage des données...")
    df_clean = df.dropna(subset=existing + ['Target']).copy()
    
    # Supprimer les colonnes temporaires
    df_clean = df_clean.drop(columns=['future_close', 'future_ret'], errors='ignore')
    
    print(f"   Lignes après nettoyage: {len(df_clean):,}")
    print(f"   Distribution Target: {df_clean['Target'].value_counts().to_dict()}")

    # 6) Sauvegarde
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(f"✅ Labeled dataset enregistré: {out_path}")
    print(f"   Features: {len(existing)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Création de labels BINAIRES (Up/Down)")
    parser.add_argument('--in_csv', default='../data/btc_usd_1-min_with_indicators.csv')
    parser.add_argument('--out_csv', default='../data/labeled_binary.csv')
    parser.add_argument('--h', type=int, default=30, help='Horizon de prédiction (minutes)')
    parser.add_argument('--no_rsi_rescale', action='store_true')
    
    args = parser.parse_args()

    build_labels_binary(
        csv_path=args.in_csv,
        out_path=args.out_csv,
        horizon=args.h,
        rsi_rescale_if_unit=not args.no_rsi_rescale
    )
