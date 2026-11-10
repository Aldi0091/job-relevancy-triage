import os
import argparse
from pipeline import data, model, evaluate
from dotenv import load_dotenv

load_dotenv()

def main():
    p = argparse.ArgumentParser(prog="job-class")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clean")
    c.add_argument("--in", dest="src", required=True)
    c.add_argument("--out", required=True)

    s = sub.add_parser("split")
    s.add_argument("--in", dest="src", required=True)
    s.add_argument("--date", default="2025-01-01")

    t = sub.add_parser("train")
    t.add_argument("--train", required=True)
    t.add_argument("--features", choices=["title", "title_desc"], default="title")
    t.add_argument("--out", required=True)

    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--k", type=int, default=50)

    sc = sub.add_parser("score")
    sc.add_argument("--model", required=True)
    sc.add_argument("--in", dest="src", required=True)
    sc.add_argument("--out", required=True)

    sy = sub.add_parser("sync")
    sy.add_argument("--model", required=True, help="Path to the .joblib model")
    sy.add_argument("--hours", type=int, default=2, help="Score jobs captured in the last N hours (default: 2)")
    sy.add_argument("--db", default=os.environ.get("DATABASE_URL", ""))

    args = p.parse_args()

    if args.cmd == "clean":
        data.clean(args.src, args.out)
    elif args.cmd == "split":
        data.split(args.src, args.date)
    elif args.cmd == "train":
        model.train(args.train, args.features, args.out)
    elif args.cmd == "eval":
        evaluate.run(args.model, args.test, args.k)
    elif args.cmd == "score":
        model.score(args.model, args.src, args.out)
    elif args.cmd == "sync":
        from pipeline.sync import score_and_sync_recent
        if not args.db:
            p.error("No DB URL: set DATABASE_URL in .env or pass --db")
        score_and_sync_recent(args.db, args.model, args.hours)

if __name__ == "__main__":
    main()

