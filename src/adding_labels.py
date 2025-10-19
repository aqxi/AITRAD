import argparse
import os
import numpy as np
import pandas as pd

def build_labels(
    csv_path: str,
    out_path: str,
    horizon: int = 1,
    threshold: float = 0.001,
    rsi_rescale_if_unit=True
):
    df = pd.read_csv(csv_path)
    
    # 2) Harmoniser types numériques
    num_cols = ['Open','High','Low','Close','Volume','ATR','RSI','Average','MA40','MA80','MA160']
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

    # 4) Label (sans fuite): future return t->t+H
    df['future_close'] = df['Close'].shift(-horizon)
    df['future_ret'] = (df['future_close'] - df['Close']) / df['Close']
    
    # Target: 0=Sell, 1=Hold, 2=Buy
    df['Target'] = 1  # Par défaut Hold
    df.loc[df['future_ret'] > threshold, 'Target'] = 2   # Buy si hausse
    df.loc[df['future_ret'] < -threshold, 'Target'] = 0  # Sell si baisse
    
    print(f"   Seuil Hold: ±{threshold*100:.2f}%")

    df_clean = df.dropna(subset=existing + ['Target']).copy()
    df_clean = df_clean.drop(columns=['future_close', 'future_ret'], errors='ignore')
    
    print(f"   Lignes après nettoyage: {len(df_clean):,}")
    print(f"   Distribution Target: {df_clean['Target'].value_counts().to_dict()}")

    # 6) Sauvegarde
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    df_clean.to_csv(out_path, index=False)
    print(f"Labeled dataset enregistré: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_csv', default='../data/btc_usd_1-min_with_indicators.csv')
    parser.add_argument('--out_csv', default='../data/labeled.csv')
    parser.add_argument('--h', type=int, default=5, help='Horizon de prédiction')
    parser.add_argument('--threshold', type=float, default=0.001, help='Seuil pour Hold (ex: 0.001 = 0.1%)')
    parser.add_argument('--no_rsi_rescale', action='store_true')
    
    args = parser.parse_args()

    build_labels(
        csv_path=args.in_csv,
        out_path=args.out_csv,
        horizon=args.h,
        threshold=args.threshold,
        rsi_rescale_if_unit=not args.no_rsi_rescale
    )