import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from pipeline.features import build_transformer

def train(train_path: str, features: str, out_path: str) -> None:
    df = pd.read_csv(train_path)
    df["description"] = df["description"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    
    X = df[["title", "description"]]
    y = df["fit_label"]

    clf = Pipeline([
        ("features", build_transformer(features)),
        # class_weight="balanced" handles the 12k vs 3k imbalance automatically
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, n_jobs=-1))
    ])

    clf.fit(X, y)
    joblib.dump(clf, out_path)
    print(f"trained {features} model -> {out_path}")

def score(model_path: str, src: str, out: str) -> None:
    clf = joblib.load(model_path)
    df = pd.read_csv(src)
    df["description"] = df["description"].fillna("").astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    
    X = df[["title", "description"]]
    probs = clf.predict_proba(X)[:, 1]
    
    df["fit_score"] = probs
    df = df.sort_values("fit_score", ascending=False)
    df.to_csv(out, index=False)
    print(f"scored {len(df)} rows -> {out}")
