import pandas as pd
import joblib
from sklearn.metrics import classification_report, average_precision_score

def run(model_path: str, test_path: str, k: int) -> None:
    clf = joblib.load(model_path)
    df = pd.read_csv(test_path)
    df["description"] = df["description"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    
    X = df[["title", "description"]]
    y = df["fit_label"]
    
    probs = clf.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    
    print("\n--- Classification Report (threshold=0.5) ---")
    print(classification_report(y, preds, target_names=["not_fit (0)", "fit (1)"]))
    print(f"PR AUC: {average_precision_score(y, probs):.4f}")
    
    top_k_idx = probs.argsort()[::-1][:k]
    top_k_true = y.iloc[top_k_idx].sum()
    print(f"\n--- Precision@{k} ---")
    print(f"In top {k} jobs: {top_k_true} are actual fits.")
    print(f"Precision@{k}: {top_k_true / k:.2%}")
