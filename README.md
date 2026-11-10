
# Job Classificator (Job relevancy triage)

A lightweight, traditional ML pipeline that scores job postings to filter out irrelevant roles and surface high-fit technical opportunities. It uses TF-IDF vectorization and Logistic Regression to predict job fit based on titles and descriptions.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Create a `.env` file in the root directory for database syncing:
```env
DATABASE_URL=postgresql://user:pass@localhost:5432/dbname
```

## Usage

The pipeline is driven by a single CLI (`main.py`). 

**1. Data Preparation**
```bash
# Clean duplicates and split chronologically (80/20)
python main.py clean --in dataset/jobs_labeled.csv --out dataset/clean.csv
python main.py split --in dataset/clean.csv --date auto
```

**2. Train & Evaluate**
```bash
# Train model (use 'title' or 'title_desc')
python main.py train --train dataset/train.csv --features title_desc --out models/title_desc_lr.joblib

# Evaluate using Precision@K and PR AUC
python main.py eval --model models/title_desc_lr.joblib --test dataset/test.csv --k 50
```

**3. Score & Sync**
```bash
# Score new jobs
python main.py score --model models/title_desc_lr.joblib --in dataset/new_jobs.csv --out dataset/scored.csv

# Push scores back to PostgreSQL (requires DATABASE_URL in .env)
python main.py sync --in dataset/scored.csv
```

## Architecture
- **Features:** TF-IDF with word and character n-grams.
- **Model:** Logistic Regression with balanced class weights.
- **Evaluation:** Focuses on Precision@K to optimize for real-world daily shortlisting rather than raw accuracy.

