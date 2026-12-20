import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import RAW, SEED, TEST_SIZE

TARGET = "Churn"


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.drop(columns=["customerID"])


def split(df: pd.DataFrame):
    train, test = train_test_split(df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    train.to_parquet("data/train.parquet")
    test.to_parquet("data/test.parquet")
    return train, test


if __name__ == "__main__":
    train, test = split(load())
    print(f"train={len(train)}  test={len(test)}  churn train={train[TARGET].mean():.3f}")
