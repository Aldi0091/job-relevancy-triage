import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

def sync(src: str, db_url: str) -> None:
    df = pd.read_csv(src)
    df["score_int"] = (df["fit_score"] * 100).astype(int)
    
    conn = psycopg2.connect(db_url)
    cur = conn.cursor()
    
    query = """
        UPDATE watched_job w
        SET fit_score = v.score, fit_scored_at = NOW()
        FROM (VALUES %s) AS v(id, score)
        WHERE w.id = v.id;
    """
    
    values = [(int(r.job_id), int(r.score_int)) for r in df.itertuples()]
    execute_values(cur, query, values)
    conn.commit()
    cur.close()
    conn.close()
    print(f"synced {len(values)} scores to Postgres")

