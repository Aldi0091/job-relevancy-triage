from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

def build_transformer(mode="title"):
    # ngram_range=(1,2) captures "machine learning" and "data engineer" as single tokens
    tfidf_params = dict(
        lowercase=True, 
        ngram_range=(1, 2), 
        min_df=2, 
        max_df=0.95, 
        sublinear_tf=True
    )
    
    if mode == "title":
        return ColumnTransformer([("t", TfidfVectorizer(**tfidf_params), "title")])
    elif mode == "title_desc":
        return ColumnTransformer([
            ("t", TfidfVectorizer(**tfidf_params), "title"),
            ("d", TfidfVectorizer(**tfidf_params, max_features=10000), "description")
        ])
    else:
        raise ValueError(f"Unknown features mode: {mode}")
