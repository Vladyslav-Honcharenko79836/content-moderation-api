import pandas as pd
from sklearn.model_selection import train_test_split


def load_uci_sms(path="data/raw/SMSSpamCollection"):
    """UCI SMS Spam Collection [21]. File format: label<TAB>text"""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3)
    df["label"] = (df["label"] == "spam").astype(int)
    return df


def load_super_sms(path, text_column="text", label_column="label", encoding="utf-8"):
    """Read an acquired Super SMS CSV with explicit text and binary labels."""
    frame = pd.read_csv(path, usecols=[text_column, label_column], encoding=encoding)
    frame = frame.rename(columns={text_column: "text", label_column: "label"})
    frame = frame.dropna(subset=["text", "label"])
    labels = frame["label"].astype("string").str.strip().str.lower()
    label_map = {"ham": 0, "spam": 1, "0": 0, "1": 1, "0.0": 0, "1.0": 1}
    mapped = labels.map(label_map)
    if mapped.isna().any():
        raise ValueError("Super SMS labels must be ham/spam or 0/1")
    return frame.assign(label=mapped.astype(int))


def clean_and_split(df, seed=42):
    """Remove empty rows and duplicates, then stratified 80/10/10 split (section 4.6)."""
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.strip() != ""]
    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"removed {before - len(df)} duplicates, {len(df)} messages left")

    train, temp = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    val, test = train_test_split(temp, test_size=0.5, stratify=temp["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
