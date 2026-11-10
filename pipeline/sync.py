import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
import joblib

def score_and_sync_recent(db_url: str, model_path: str, hours: int = 2) -> None:
    # 1. Load the trained model
    clf = joblib.load(model_path)
    
    # 2. Connect to DB and fetch recent jobs
    conn = psycopg2.connect(db_url)
    cur = conn.cursor()
    
    fetch_query = f"""
        SELECT id, title, description_text AS description
        FROM watched_job
        WHERE captured_at >= NOW() - INTERVAL '{hours} hours'
          AND title <> '' 
          AND description_text <> ''
    """
    cur.execute(fetch_query)
    records = cur.fetchall()
    
    if not records:
        print(f"ℹ️ No jobs found in the last {hours} hours.")
        cur.close()
        conn.close()
        return
        
    df = pd.DataFrame(records, columns=["job_id", "title", "description"])
    print(f"📥 Fetched {len(df)} jobs from the last {hours} hours...")
    
    # 3. Score them using the model
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    
    probs = clf.predict_proba(df[["title", "description"]])[:, 1]
    df["score_int"] = (probs * 100).astype(int)
    
    # 4. Update the database
    update_query = """
        UPDATE watched_job w
        SET fit_score = v.score, fit_scored_at = NOW()
        FROM (VALUES %s) AS v(id, score)
        WHERE w.id = v.id;
    """
    
    values = [(int(r.job_id), int(r.score_int)) for r in df.itertuples()]
    execute_values(cur, update_query, values)
    conn.commit()
    
    cur.close()
    conn.close()
    print(f"✅ Successfully scored and synced {len(values)} jobs to Postgres.")