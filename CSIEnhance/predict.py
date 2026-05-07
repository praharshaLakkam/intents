import argparse
import re
from pathlib import Path

import joblib


MODEL_PATH = Path("artifacts/model.joblib")


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single intent prediction")
    parser.add_argument("sentence", type=str, help="Sentence to classify")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_PATH,
        help="Trained model artifact path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(
            f"Model not found at '{args.model_path}'. Run 'python train_model.py' first."
        )

    payload = joblib.load(args.model_path)
    pipeline = payload["pipeline"]

    sentence = normalize_text(args.sentence)
    probabilities = pipeline.predict_proba([sentence])[0]
    labels = pipeline.classes_

    best_index = int(probabilities.argmax())
    print(f"Sentence: {args.sentence}")
    print(f"Predicted intent: {labels[best_index]}")
    print(f"Confidence: {float(probabilities[best_index]):.4f}")


if __name__ == "__main__":
    main()

