import pandas as pd


def clean(src: str, out: str) -> None:
    df = pd.read_csv(src)
    n0 = len(df)
    df["title"] = df["title"].astype(str).str.strip()
    df["description"] = df["description"].astype(str).str.strip()
    df = df[(df["title"] != "") & (df["description"] != "")]
    df = df.drop_duplicates(subset=["title", "description"])
    df.to_csv(out, index=False)
    print(f"clean: {n0} -> {len(df)} rows (dropped {n0 - len(df)})")

def split(src: str, date: str) -> None:
    df = pd.read_csv(src)
    df["posted_at"] = pd.to_datetime(df["posted_at"], errors="coerce")
    df = df.dropna(subset=["posted_at"]).sort_values("posted_at")

    cut = df["posted_at"].quantile(0.8) if date == "auto" else pd.Timestamp(date)
    train = df[df["posted_at"] < cut]
    test = df[df["posted_at"] >= cut]

    train.to_csv("dataset/train.csv", index=False)
    test.to_csv("dataset/test.csv", index=False)

    print(f"cut: {cut}")
    for name, part in (("train", train), ("test", test)):
        pos = int(part["fit_label"].sum())
        print(f"{name}: {len(part)} rows | pos={pos} neg={len(part) - pos}")
