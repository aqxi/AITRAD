import os
import argparse
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

import os
import argparse
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

def main(args):
    os.makedirs("../models", exist_ok=True)
    os.makedirs("../reports", exist_ok=True)
    os.makedirs("../data/processed", exist_ok=True)

    print(f"📂 Chargement des données: {args.in_csv}")
    df = pd.read_csv(args.in_csv)
    
    # Ensure time order
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"])
        df = df.sort_values("Timestamp")
    else:
        df = df.sort_index()

    # Drop obvious non-feature columns and rows with NaNs
    drop_cols = [c for c in ["Timestamp", "future_ret", "future_close"] if c in df.columns]
    assert "Target" in df.columns, "Target not found — please run your labeling step first."
    feat_cols = [c for c in df.columns if c not in (drop_cols + ["Target"])]

    # Convert to numeric (robustness) and drop remaining NaNs
    df[feat_cols + ["Target"]] = df[feat_cols + ["Target"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=feat_cols + ["Target"]).reset_index(drop=True)

    X = df[feat_cols].values
    y = df["Target"].values.astype(int)
    
    # Vérifier le nombre de classes
    n_classes = len(np.unique(y))
    print(f"📊 Nombre de classes détectées: {n_classes}")
    print(f"   Distribution: {pd.Series(y).value_counts().sort_index().to_dict()}")
    print(f"   Features: {len(feat_cols)} colonnes")
    print(f"   Samples: {len(df):,} lignes")

    # Time split: 70/15/15 (adjust with --train_size/--val_size)
    n = len(df)
    n_train = int(n * args.train_size)
    n_val   = int(n * (args.train_size + args.val_size))

    X_train, y_train = X[:n_train], y[:n_train]
    X_val,   y_val   = X[n_train:n_val], y[n_train:n_val]
    X_test,  y_test  = X[n_val:], y[n_val:]
    
    print(f"\n📈 Split temporel:")
    print(f"   Train: {len(X_train):,} ({args.train_size*100:.0f}%)")
    print(f"   Val:   {len(X_val):,} ({args.val_size*100:.0f}%)")
    print(f"   Test:  {len(X_test):,} ({(1-args.train_size-args.val_size)*100:.0f}%)")

    # Configuration du modèle selon le nombre de classes
    if n_classes == 2:
        # Classification binaire
        objective = "binary:logistic"
        eval_metric = "logloss"
    else:
        # Classification multi-classe (0=Sell, 1=Hold, 2=Buy)
        objective = "multi:softprob"
        eval_metric = "mlogloss"

    print(f"\n🤖 Entraînement du modèle XGBoost ({objective})...")
    model = XGBClassifier(
        objective=objective,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_lambda=args.reg_lambda,
        random_state=42,
        tree_method="hist",
        n_jobs=-1,
        early_stopping_rounds=args.early_stopping,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    # --- Validation metrics ---
    print(f"\n{'='*60}")
    print("📊 VALIDATION SET")
    print('='*60)
    y_pred_val = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_pred_val)
    val_f1 = f1_score(y_val, y_pred_val, average='weighted')
    print(f"Accuracy: {val_acc:.4f}")
    print(f"F1-Score (weighted): {val_f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred_val))
    
    # --- Test metrics ---
    print(f"\n{'='*60}")
    print("🎯 TEST SET")
    print('='*60)
    y_pred_test = model.predict(X_test)
    proba_test = model.predict_proba(X_test)
    
    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test, average='weighted')
    
    print(f"Accuracy: {test_acc:.4f}")
    print(f"F1-Score (weighted): {test_f1:.4f}")
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred_test)
    print(cm)
    
    print("\nClassification Report:")
    if n_classes == 3:
        target_names = ['Sell (0)', 'Hold (1)', 'Buy (2)']
    else:
        target_names = ['Down (0)', 'Up (1)']
    print(classification_report(y_test, y_pred_test, target_names=target_names, zero_division=0))

    # Save artifacts
    print(f"\n💾 Sauvegarde des résultats...")
    model.save_model("../models/xgb.json")
    
    # Feature importances
    feat_imp = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
    feat_imp.to_csv("../reports/feature_importances.csv")
    print(f"   ✅ Modèle: models/xgb.json")
    print(f"   ✅ Feature importances: reports/feature_importances.csv")
    
    # Top 10 features
    print("\n🔝 Top 10 Features:")
    for i, (feat, imp) in enumerate(feat_imp.head(10).items(), 1):
        print(f"   {i}. {feat}: {imp:.4f}")

    # Save predictions aligned with timestamps
    out_pred = df.iloc[n_val:].copy()
    out_pred["pred"] = y_pred_test
    
    # Ajouter les probabilités pour chaque classe
    for i in range(n_classes):
        if n_classes == 3:
            class_name = ['Sell', 'Hold', 'Buy'][i]
        else:
            class_name = ['Down', 'Up'][i]
        out_pred[f"proba_{class_name}"] = proba_test[:, i]
    
    # Sélectionner les colonnes pertinentes
    cols_to_save = ["Timestamp", "Close", "Target", "pred"] + [c for c in out_pred.columns if c.startswith("proba_")]
    cols_to_save = [c for c in cols_to_save if c in out_pred.columns]
    
    out_pred[cols_to_save].to_csv("../data/processed/test_predictions.csv", index=False)
    print(f"Prédictions: data/processed/test_predictions.csv")
    
    print(f"\n{'='*60}")
    print("✅ Entraînement terminé avec succès!")
    print('='*60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraînement XGBoost pour prédiction BTC")
    parser.add_argument("--in_csv", type=str, default="../data/labeled_binary.csv", help="Labeled CSV with features + Target")
    parser.add_argument("--train_size", type=float, default=0.70, help="Proportion pour train set")
    parser.add_argument("--val_size", type=float, default=0.15, help="Proportion pour validation set")
    parser.add_argument("--n_estimators", type=int, default=1000, help="Nombre d'arbres (epochs)")
    parser.add_argument("--learning_rate", type=float, default=0.03, help="Learning rate")
    parser.add_argument("--max_depth", type=int, default=8, help="Profondeur max des arbres")
    parser.add_argument("--subsample", type=float, default=0.8, help="Subsample ratio")
    parser.add_argument("--colsample_bytree", type=float, default=0.8, help="Feature sampling ratio")
    parser.add_argument("--reg_lambda", type=float, default=1.0, help="L2 regularization")
    parser.add_argument("--early_stopping", type=int, default=100, help="Early stopping rounds")
    args = parser.parse_args()
    main(args)
