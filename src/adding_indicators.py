import ta as ta
import pandas as pd

def add_indicators(df):
    # helper to find column name case-insensitively
    def _col(*candidates):
        for c in candidates:
            if c in df.columns:
                return c
        for c in candidates:
            cl = c.lower()
            if cl in df.columns:
                return cl
        raise KeyError(f"None of the columns {candidates} found in dataframe")

    high_col = _col("High", "high")
    low_col = _col("Low", "low")
    close_col = _col("Close", "close")
    volume_col = _col("Volume", "volume")

    print("📊 Ajout des indicateurs techniques...")
    
    # === INDICATEURS DE BASE ===
    print("   - ATR, RSI, Moving Averages...")
    
    # ATR (window=20)
    atr = ta.volatility.AverageTrueRange(
        high=df[high_col],
        low=df[low_col],
        close=df[close_col],
        window=20
    )
    df['ATR'] = atr.average_true_range()

    # RSI (window=14)
    rsi = ta.momentum.RSIIndicator(close=df[close_col], window=14)
    df['RSI'] = rsi.rsi()

    # Mid price / Average (high+low)/2
    df['Average'] = (df[high_col] + df[low_col]) / 2

    # Simple moving averages on close
    df['MA40'] = ta.trend.SMAIndicator(close=df[close_col], window=40).sma_indicator()
    df['MA80'] = ta.trend.SMAIndicator(close=df[close_col], window=80).sma_indicator()
    df['MA160'] = ta.trend.SMAIndicator(close=df[close_col], window=160).sma_indicator()
    
    # === INDICATEURS AVANCÉS ===
    
    # 1. MACD
    print("   - MACD...")
    macd = ta.trend.MACD(df[close_col])
    df['MACD'] = macd.macd()
    df['MACD_signal'] = macd.macd_signal()
    df['MACD_diff'] = macd.macd_diff()
    
    # 2. Bollinger Bands
    print("   - Bollinger Bands...")
    bollinger = ta.volatility.BollingerBands(df[close_col], window=20, window_dev=2)
    df['BB_high'] = bollinger.bollinger_hband()
    df['BB_mid'] = bollinger.bollinger_mavg()
    df['BB_low'] = bollinger.bollinger_lband()
    df['BB_width'] = bollinger.bollinger_wband()
    df['BB_pband'] = bollinger.bollinger_pband()
    
    # 3. Stochastic Oscillator
    print("   - Stochastic...")
    stoch = ta.momentum.StochasticOscillator(df[high_col], df[low_col], df[close_col], window=14, smooth_window=3)
    df['Stoch_K'] = stoch.stoch()
    df['Stoch_D'] = stoch.stoch_signal()
    
    # 4. RSI multi-périodes
    print("   - RSI multi-périodes...")
    df['RSI_7'] = ta.momentum.rsi(df[close_col], window=7)
    df['RSI_21'] = ta.momentum.rsi(df[close_col], window=21)
    
    # 5. Rate of Change (ROC)
    print("   - Rate of Change...")
    df['ROC_10'] = ta.momentum.roc(df[close_col], window=10)
    df['ROC_20'] = ta.momentum.roc(df[close_col], window=20)
    
    # 6. Williams %R
    print("   - Williams %R...")
    df['Williams_R'] = ta.momentum.williams_r(df[high_col], df[low_col], df[close_col], lbp=14)
    
    # 7. Money Flow Index (MFI)
    print("   - Money Flow Index...")
    df['MFI'] = ta.volume.money_flow_index(df[high_col], df[low_col], df[close_col], df[volume_col], window=14)
    
    # 8. On-Balance Volume (OBV)
    print("   - On-Balance Volume...")
    df['OBV'] = ta.volume.on_balance_volume(df[close_col], df[volume_col])
    
    # 9. ADX (Force de tendance)
    print("   - ADX...")
    df['ADX'] = ta.trend.adx(df[high_col], df[low_col], df[close_col], window=14)
    
    # 10. CCI
    print("   - CCI...")
    df['CCI'] = ta.trend.cci(df[high_col], df[low_col], df[close_col], window=20)
    
    # 11. EMA
    print("   - EMA...")
    df['EMA_12'] = ta.trend.ema_indicator(df[close_col], window=12)
    df['EMA_26'] = ta.trend.ema_indicator(df[close_col], window=26)
    
    # 12. Momentum
    print("   - Momentum...")
    df['Momentum'] = df[close_col] - df[close_col].shift(10)
    
    # 13. Divergences (Distance from MAs)
    print("   - Price divergences...")
    df['Close_MA40_diff'] = (df[close_col] - df['MA40']) / df['MA40'] * 100
    df['Close_MA80_diff'] = (df[close_col] - df['MA80']) / df['MA80'] * 100
    
    # 14. Volatility
    print("   - Volatility indicators...")
    df['High_Low_Pct'] = (df[high_col] - df[low_col]) / df[low_col] * 100
    
    # === CANDLESTICK PATTERNS ===
    print("   - Candlestick Patterns...")
    
    open_col = _col("Open", "open")
    
    # Body size (différence Open-Close)
    df['Body'] = df[close_col] - df[open_col]
    df['Body_Pct'] = (df['Body'] / df[open_col]) * 100
    
    # Upper and Lower shadows (wicks)
    df['Upper_Shadow'] = df[high_col] - df[[open_col, close_col]].max(axis=1)
    df['Lower_Shadow'] = df[[open_col, close_col]].min(axis=1) - df[low_col]
    
    # Shadow ratios
    df['Upper_Shadow_Pct'] = (df['Upper_Shadow'] / df[close_col]) * 100
    df['Lower_Shadow_Pct'] = (df['Lower_Shadow'] / df[close_col]) * 100
    
    # Candle direction (1 = bullish, -1 = bearish, 0 = doji)
    df['Candle_Direction'] = 0
    df.loc[df[close_col] > df[open_col], 'Candle_Direction'] = 1
    df.loc[df[close_col] < df[open_col], 'Candle_Direction'] = -1
    
    # Doji pattern (body très petit)
    doji_threshold = 0.1  # 0.1% du prix
    df['Is_Doji'] = (abs(df['Body_Pct']) < doji_threshold).astype(int)
    
    # Hammer / Hanging Man (long lower shadow, small body, small upper shadow)
    df['Is_Hammer'] = ((df['Lower_Shadow'] > 2 * abs(df['Body'])) & 
                       (df['Upper_Shadow'] < abs(df['Body']))).astype(int)
    
    # Shooting Star / Inverted Hammer (long upper shadow, small body, small lower shadow)
    df['Is_Shooting_Star'] = ((df['Upper_Shadow'] > 2 * abs(df['Body'])) & 
                               (df['Lower_Shadow'] < abs(df['Body']))).astype(int)
    
    # Marubozu (no shadows, strong direction)
    df['Is_Marubozu'] = ((df['Upper_Shadow_Pct'] < 0.1) & 
                         (df['Lower_Shadow_Pct'] < 0.1) & 
                         (abs(df['Body_Pct']) > 0.5)).astype(int)
    
    # Engulfing patterns (current candle engulfs previous)
    df['Bullish_Engulfing'] = 0
    df['Bearish_Engulfing'] = 0
    
    for i in range(1, len(df)):
        # Bullish Engulfing
        if (df[close_col].iloc[i-1] < df[open_col].iloc[i-1] and  # Previous bearish
            df[close_col].iloc[i] > df[open_col].iloc[i] and      # Current bullish
            df[open_col].iloc[i] < df[close_col].iloc[i-1] and    # Opens below prev close
            df[close_col].iloc[i] > df[open_col].iloc[i-1]):      # Closes above prev open
            df.loc[df.index[i], 'Bullish_Engulfing'] = 1
        
        # Bearish Engulfing
        if (df[close_col].iloc[i-1] > df[open_col].iloc[i-1] and  # Previous bullish
            df[close_col].iloc[i] < df[open_col].iloc[i] and      # Current bearish
            df[open_col].iloc[i] > df[close_col].iloc[i-1] and    # Opens above prev close
            df[close_col].iloc[i] < df[open_col].iloc[i-1]):      # Closes below prev open
            df.loc[df.index[i], 'Bearish_Engulfing'] = 1
    
    # Consecutive candles (trend strength)
    df['Consecutive_Up'] = 0
    df['Consecutive_Down'] = 0
    
    count_up = 0
    count_down = 0
    for i in range(len(df)):
        if df['Candle_Direction'].iloc[i] == 1:
            count_up += 1
            count_down = 0
        elif df['Candle_Direction'].iloc[i] == -1:
            count_down += 1
            count_up = 0
        else:
            count_up = 0
            count_down = 0
        df.loc[df.index[i], 'Consecutive_Up'] = count_up
        df.loc[df.index[i], 'Consecutive_Down'] = count_down
    
    # Gap detection (difference between current open and previous close)
    df['Gap'] = df[open_col] - df[close_col].shift(1)
    df['Gap_Pct'] = (df['Gap'] / df[close_col].shift(1)) * 100
    
    # Body to Range ratio (how much of the range is the body)
    candle_range = df[high_col] - df[low_col]
    df['Body_Range_Ratio'] = abs(df['Body']) / candle_range.replace(0, 1)  # Avoid division by zero
    
    print(f"✅ Total: {len(df.columns)} colonnes (incluant {len(df.columns) - 6} indicateurs)")
    
    return df

if __name__ == "__main__":
    import sys
    import os
    
    # Chemins relatifs depuis src/
    input_file = "../data/cleaned_btcusd_1-min_data.csv"
    output_file = "../data/btc_usd_1-min_with_indicators.csv"

    print(f"📂 Lecture: {input_file}")
    if not os.path.exists(input_file):
        print(f"❌ Fichier introuvable: {input_file}")
        sys.exit(1)
    
    data = pd.read_csv(input_file)
    print(f"   Lignes: {len(data):,}")
    
    data = add_indicators(data)
    
    # Supprimer les NaN
    print("\n🧹 Suppression des NaN...")
    before = len(data)
    data = data.dropna()
    after = len(data)
    print(f"   Lignes supprimées: {before - after:,}")
    print(f"   Lignes finales: {after:,}")
    
    data.to_csv(output_file, index=False)
    print(f"\n✅ Sauvegardé: {output_file}")