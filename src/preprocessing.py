import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "deceptive-opinion.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"

RANDOM_STATE = 9000
N_SPLITS = 5

# Run codes below to be able to use the cleaned data and TF-IDF settings:
# from src.preprocessing import load_clean_data, get_folds, get_all_fold_features
# clean_df = load_clean_data()
# folds = get_folds(clean_df)
# fold_features = get_all_fold_features(clean_df, folds)

# Data Preprocessing

# Step 4: Clean data and prepare labels
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_clean_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df["word_count"] = df["text"].fillna("").str.split().str.len()
    # Remove missing and empty reviews
    clean_df = df.copy()
    clean_df = clean_df.dropna(subset=["text", "deceptive", "hotel"])

    clean_df["review_text"] = clean_df["text"].apply(clean_text)
    clean_df = clean_df[clean_df["review_text"].str.len() > 0].copy()

    # Encode labels
    clean_df["label"] = clean_df["deceptive"].map({
        "truthful": 0,
        "deceptive": 1
    })

    # Validate labels and reset index
    assert clean_df["label"].notna().all()
    clean_df["label"] = clean_df["label"].astype(int)
    clean_df = clean_df.reset_index(drop=True)
    return clean_df


def get_folds(clean_df):
    # Step 5: Hotel-grouped 5-fold cross-validation
    # Prepare text, labels, and hotel groups
    X_text = clean_df["review_text"]
    y = clean_df["label"]
    groups = clean_df["hotel"]

    # Create hotel-grouped 5-fold splits
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    folds = list(cv.split(X_text, y, groups=groups))
    return folds


# Step 6: TF-IDF
def get_fold_features(clean_df, train_idx, val_idx):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), # Extract unigrams and bigrams
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    # Fit TF-IDF on training data
    X_train = vectorizer.fit_transform(clean_df.iloc[train_idx]["review_text"])
    X_val = vectorizer.transform(clean_df.iloc[val_idx]["review_text"])

    # Extract labels
    y_train = clean_df.iloc[train_idx]["label"].to_numpy()
    y_val = clean_df.iloc[val_idx]["label"].to_numpy()

    return X_train, X_val, y_train, y_val, vectorizer


def get_all_fold_features(clean_df, folds):
    # Generate TF-IDF features for all five folds
    fold_features = []

    for train_idx, val_idx in folds:
        X_train, X_val, y_train, y_val, vectorizer = get_fold_features(
            clean_df, train_idx, val_idx
        )

        fold_features.append((X_train, X_val, y_train, y_val))
    return fold_features


def run_eda(df):
    import matplotlib.pyplot as plt

    # Step 1: Load dataset


    print("Dataset shape:", df.shape)
    print(df.head())

    # Data inspection
    print("\nMissing values:")
    print(df.isna().sum())

    print("\nClass distribution:")
    print(df["deceptive"].value_counts())

    print("\nSentiment distribution:")
    print(df["polarity"].value_counts())

    print("\nNumber of hotels:", df["hotel"].nunique())

    # Step 2: Check duplicates and label consistency
    print("Duplicate reviews:", df.duplicated(subset=["text"]).sum()) # Check duplicate reviews

    conflicts = df.groupby("text")["deceptive"].nunique() # Check conflicting labels
    print("Conflicting labels:", (conflicts > 1).sum())

    # Step 3: EDA
    # Reviews by hotel
    hotel_counts = df.groupby(["hotel", "deceptive"]).size().unstack(fill_value=0)
    print(hotel_counts)
    hotel_counts.plot(kind="bar", stacked=True, figsize=(12, 4), title="Reviews by hotel and label")
    plt.xlabel("Hotel")
    plt.ylabel("Number of reviews")
    plt.tight_layout()
    plt.show()

    # Review length Distribution
    df["word_count"] = df["text"].fillna("").str.split().str.len()
    print(df.groupby("deceptive")["word_count"].describe().round(1))

    plt.figure(figsize=(8, 4))
    for label in ["truthful", "deceptive"]:
        plt.hist(df.loc[df["deceptive"] == label, "word_count"], bins=30, alpha=0.5, label=label)
    plt.xlabel("Words per review")
    plt.ylabel("Count")
    plt.title("Review length distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()


def save_outputs(clean_df, folds):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    groups = clean_df["hotel"]
    y = clean_df["label"]
    # Check hotel leakage
    fold_summary = []
    fold_rows = []
    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        train_hotels = set(groups.iloc[train_idx])
        val_hotels = set(groups.iloc[val_idx])
        assert train_hotels.isdisjoint(val_hotels)
        fold_summary.append({
            "fold": fold_id,
            "train_reviews": len(train_idx),
            "val_reviews": len(val_idx),
            "train_hotels": len(train_hotels),
            "val_hotels": len(val_hotels),
            "train_deceptive_rate": round(y.iloc[train_idx].mean(), 3),
            "val_deceptive_rate": round(y.iloc[val_idx].mean(), 3),
        })
        fold_rows.extend(
            {"row_index": int(idx), "fold": fold_id}
            for idx in val_idx
        )

    summary_df = pd.DataFrame(fold_summary)
    print(summary_df)
    # Save cleaned data to outputs
    clean_df.to_csv(OUTPUT_DIR / "cleaned_reviews.csv", index=False)
    # Save fold assignments
    fold_assignment = pd.DataFrame(fold_rows).sort_values("row_index")
    fold_assignment.to_csv(OUTPUT_DIR / "fold_assignments.csv", index=False)


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    run_eda(df)
    clean_df = load_clean_data()
    folds = get_folds(clean_df)
    save_outputs(clean_df, folds)
    fold_features = get_all_fold_features(clean_df, folds)
    print("Number of folds processed:", len(fold_features))
