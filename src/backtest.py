# backtest.py
import argparse
import pandas as pd
import numpy as np

def main(args):
    print(f"📂 Chargement des prédictions: {args.pred_csv}")
    # Load test predictions (from train_xgboost.py)
    pred = pd.read_csv(args.pred_csv, parse_dates=["Timestamp"])
    pred = pred.sort_values("Timestamp").reset_index(drop=True)
    
    print(f"   Lignes: {len(pred):,}")
    print(f"   Colonnes: {list(pred.columns)}")

    # Détection du mode: binaire ou multi-classe
    if "proba_Buy" in pred.columns and "proba_Sell" in pred.columns:
        # Mode 3 classes (Sell/Hold/Buy)
        print("\n🎯 Mode: Classification 3 classes (Sell/Hold/Buy)")
        
        # Stratégie de trading basée sur les probabilités
        # Signal: 1 (long/buy), 0 (hold/neutral), -1 (short/sell)
        pred["signal"] = 0  # Par défaut: Hold
        
        # Conditions pour Buy et Sell basées sur seuils
        buy_threshold = args.buy_threshold
        sell_threshold = args.sell_threshold
        
        # Si proba_Buy > seuil ET c'est la classe dominante => Long
        pred.loc[pred["proba_Buy"] > buy_threshold, "signal"] = 1
        
        # Si proba_Sell > seuil ET c'est la classe dominante => Short
        pred.loc[pred["proba_Sell"] > sell_threshold, "signal"] = -1
        
        print(f"   Seuil Buy: {buy_threshold:.2f}")
        print(f"   Seuil Sell: {sell_threshold:.2f}")
        
    elif "proba_Up" in pred.columns and "proba_Down" in pred.columns:
        # Mode binaire avec proba_Up/Down (nouveau système)
        print("\n🎯 Mode: Classification binaire (Down/Up)")
        thr = args.threshold if args.threshold >= 0 else 0.5
        # Si proba_Up > seuil => Long, sinon Short
        pred["signal"] = np.where(pred["proba_Up"] >= thr, 1, -1)
        print(f"   Seuil: {thr:.3f}")
        
    elif "proba_buy" in pred.columns:
        # Mode binaire (ancien système avec proba_buy)
        print("\n🎯 Mode: Classification binaire (proba_buy)")
        thr = args.threshold if args.threshold >= 0 else 0.5
        pred["signal"] = np.where(pred["proba_buy"] >= thr, 1, -1)
        print(f"   Seuil: {thr:.3f}")
    else:
        raise ValueError("Colonnes de probabilités non trouvées. Exécutez train_xgboost.py d'abord.")
    
    # Distribution des signaux
    signal_dist = pred["signal"].value_counts().sort_index()
    print(f"\n📊 Distribution des signaux:")
    signal_map = {-1: "Short/Sell", 0: "Hold/Neutral", 1: "Long/Buy"}
    for sig, count in signal_dist.items():
        pct = count / len(pred) * 100
        print(f"   {signal_map.get(sig, sig)}: {count:,} ({pct:.1f}%)")

    # Next-bar return (simple % return). We assume entry at close t, exit at close t+1
    pred["ret_1"] = pred["Close"].pct_change().shift(-1)

    # Turnover => transaction cost per signal flip
    pred["turnover"] = (pred["signal"].diff().abs().fillna(0) > 0).astype(int)
    cost = args.cost_bps / 10000.0  # bps -> decimal

    # Strategy return: signal * market_return - transaction_costs
    # Pour Hold (signal=0), pas de return ni de coût
    pred["strategy_ret"] = pred["signal"] * pred["ret_1"] - cost * pred["turnover"]
    pred["strategy_ret"] = pred["strategy_ret"].fillna(0)
    
    # Equity curve
    pred["equity_curve"] = (1 + pred["strategy_ret"]).cumprod()

    # Buy & Hold benchmark
    pred["bh_equity"] = (1 + pred["ret_1"].fillna(0)).cumprod()

    # Basic stats
    print(f"\n{'='*60}")
    print("📈 RÉSULTATS DU BACKTEST")
    print('='*60)
    
    initial_capital = 1.0
    final_equity = pred["equity_curve"].iloc[-1]
    total_ret = final_equity - initial_capital
    
    bh_final = pred["bh_equity"].iloc[-1]
    bh_ret = bh_final - initial_capital
    
    # Nombre de trades
    n_trades = pred["turnover"].sum()
    total_cost = n_trades * cost
    
    # Hit ratio (pourcentage de trades gagnants)
    winning_trades = (pred["strategy_ret"] > 0).sum()
    total_periods = pred["strategy_ret"].count()
    hit_ratio = winning_trades / total_periods if total_periods > 0 else 0
    
    # Annualization factor
    ann_factor = args.annualization
    
    # CAGR
    n_periods = len(pred)
    years = n_periods / ann_factor
    cagr = (final_equity ** (1 / years) - 1) if years > 0 else 0
    bh_cagr = (bh_final ** (1 / years) - 1) if years > 0 else 0

    # Sharpe (simple, no risk-free)
    sr = (pred["strategy_ret"].mean() / (pred["strategy_ret"].std() + 1e-12)) * np.sqrt(ann_factor)
    
    # Max Drawdown
    cummax = pred["equity_curve"].cummax()
    drawdown = (pred["equity_curve"] - cummax) / cummax
    max_dd = drawdown.min()

    print(f"\n💰 Performance:")
    print(f"   Capital initial:        ${initial_capital:,.2f}")
    print(f"   Capital final:          ${final_equity:,.2f}")
    print(f"   Return total:           {total_ret*100:,.2f}%")
    print(f"   CAGR:                   {cagr*100:.2f}%")
    
    print(f"\n📊 Benchmarks:")
    print(f"   Buy & Hold Return:      {bh_ret*100:,.2f}%")
    print(f"   Buy & Hold CAGR:        {bh_cagr*100:.2f}%")
    print(f"   Alpha vs B&H:           {(total_ret - bh_ret)*100:,.2f}%")
    
    print(f"\n⚖️ Risque:")
    print(f"   Sharpe Ratio:           {sr:.2f}")
    print(f"   Max Drawdown:           {max_dd*100:.2f}%")
    print(f"   Volatilité (annualisée): {pred['strategy_ret'].std() * np.sqrt(ann_factor) * 100:.2f}%")
    
    print(f"\n🔄 Trading:")
    print(f"   Nombre de trades:       {int(n_trades):,}")
    print(f"   Coût total (bps):       {args.cost_bps} bps/trade")
    print(f"   Coût total ($):         ${total_cost:,.4f}")
    print(f"   Hit Ratio:              {hit_ratio*100:.1f}%")
    print(f"   Trades par jour:        {n_trades/n_periods*ann_factor:.1f}")

    # Save detailed trace
    out_cols = ["Timestamp", "Close", "Target", "signal", "ret_1", "turnover", "strategy_ret", "equity_curve", "bh_equity"]
    
    # Ajouter les colonnes de proba si elles existent
    prob_cols = [c for c in pred.columns if c.startswith("proba_")]
    out_cols = out_cols + prob_cols
    
    # Ajouter pred si elle existe
    if "pred" in pred.columns:
        out_cols.insert(3, "pred")
    
    # Filtrer les colonnes qui existent réellement
    out_cols = [c for c in out_cols if c in pred.columns]
    
    pred[out_cols].to_csv("../data/processed/backtest_trace.csv", index=False)
    
    print(f"\n💾 Sauvegarde:")
    print(f"   ✅ Trace détaillée: data/processed/backtest_trace.csv")
    print(f"\n{'='*60}")
    print("✅ Backtest terminé avec succès!")
    print('='*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest de stratégie de trading sur prédictions XGBoost")
    parser.add_argument("--pred_csv", type=str, default="../data/processed/test_predictions.csv", 
                        help="Fichier CSV avec les prédictions")
    parser.add_argument("--threshold", type=float, default=-1.0, 
                        help="Seuil de décision pour mode binaire (défaut: 0.5)")
    parser.add_argument("--buy_threshold", type=float, default=0.4, 
                        help="Seuil de probabilité pour signal BUY en mode 3 classes")
    parser.add_argument("--sell_threshold", type=float, default=0.4, 
                        help="Seuil de probabilité pour signal SELL en mode 3 classes")
    parser.add_argument("--cost_bps", type=float, default=5.0, 
                        help="Coûts de transaction en basis points par trade")
    parser.add_argument("--annualization", type=float, default=525600.0, 
                        help="Nombre de périodes par an (525600 = minutes par an pour données 1-min)")
    args = parser.parse_args()
    main(args)
