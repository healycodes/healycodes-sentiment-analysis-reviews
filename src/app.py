"""Score customer reviews with a pretrained sentiment model.

Reads data/raw/reviews.csv and writes data/processed/reviews_with_sentiment.csv.

Run it from the project root with: python src/app.py
"""

from pathlib import Path

import pandas as pd
from transformers import pipeline

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "raw" / "reviews.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "reviews_with_sentiment.csv"

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
# Exact commit of the model, so everyone gets the same weights.
MODEL_REVISION = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"

BANDS = {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}


def load_model():
    return pipeline("sentiment-analysis", model=MODEL_NAME, revision=MODEL_REVISION)


def add_sentiment(reviews, model):
    """Return a copy of the reviews with predicted stars, confidence and band."""
    results = model(reviews["review_text"].tolist(), batch_size=32, truncation=True)
    scored = reviews.copy()
    # Labels look like "4 stars", so the first character is the number.
    scored["predicted_stars"] = [int(result["label"][0]) for result in results]
    scored["confidence"] = [round(result["score"], 4) for result in results]
    scored["sentiment"] = scored["predicted_stars"].map(BANDS)
    return scored


def main():
    reviews = pd.read_csv(INPUT_PATH)
    scored = add_sentiment(reviews, load_model())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(OUTPUT_PATH, index=False)

    print(f"Scored {len(scored)} reviews -> {OUTPUT_PATH.relative_to(ROOT)}")
    print(scored["sentiment"].value_counts(normalize=True).mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
