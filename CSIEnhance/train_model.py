import argparse
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def load_dataset(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at '{csv_path}'.")

    df = pd.read_csv(csv_path)

    # Handle both 'sentence' and 'question' column names
    text_col = None
    if "sentence" in df.columns:
        text_col = "sentence"
    elif "question" in df.columns:
        text_col = "question"
        df = df.rename(columns={"question": "sentence"})
    else:
        raise ValueError("Dataset must have 'sentence' or 'question' column")

    if "category" not in df.columns:
        raise ValueError("Dataset must have 'category' column")

    df = df.dropna(subset=["sentence", "category"]).copy()
    df["sentence"] = df["sentence"].map(normalize_text)
    df["category"] = df["category"].astype(str).str.strip()
    df = df[(df["sentence"] != "") & (df["category"] != "")]

    if df.empty:
        raise ValueError("Dataset has no usable rows after preprocessing.")

    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def train_and_save(data_path: Path, model_path: Path, test_size: float) -> None:
    df = load_dataset(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        df["sentence"],
        df["category"],
        test_size=test_size,
        random_state=42,
        stratify=df["category"],
    )

    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=5000,
                ),
            ),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(random_state=42),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Rows loaded: {len(df)}")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))

    labels = sorted(df["category"].unique())
    matrix = confusion_matrix(y_test, y_pred, labels=labels)
    matrix_df = pd.DataFrame(matrix, index=labels, columns=labels)
    print("Confusion matrix (rows=true, cols=pred):")
    print(matrix_df)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"pipeline": pipeline, "labels": labels}
    joblib.dump(payload, model_path)
    print(f"\nSaved model to: {model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train intent classification model")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/data_shuffled.csv"),
        help="Path to CSV file with sentence/category columns",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/model.joblib"),
        help="Path where trained model artifact is saved",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split ratio",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_save(args.data_path, args.model_path, args.test_size)

