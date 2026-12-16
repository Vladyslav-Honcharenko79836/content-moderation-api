import pandas as pd
from sklearn.model_selection import train_test_split


def load_uci_sms(path="data/raw/SMSSpamCollection"):
    """UCI SMS Spam Collection [21]. File format: label<TAB>text"""
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], quoting=3)
    df["label"] = (df["label"] == "spam").astype(int)
    return df


def load_super_sms(path):
    # TODO: Super SMS dataset [14] (67k messages) - main dataset for the spam model.
    # Need to download it from the authors release and check the column names.
    raise NotImplementedError("Super SMS loader not done yet")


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
