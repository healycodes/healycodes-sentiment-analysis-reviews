# Sentiment Analysis on Customer Reviews: WeLoveReviews

Does the text of 500 café reviews match the café's 4.5-star average? This project scores every review with a pretrained Hugging Face model and checks where the model is wrong.

**Answer:** yes. The model reads 82.4% of the reviews as positive, 8.2% as neutral and 9.4% as negative, with an average of 4.40 stars. Most of the gap comes from 16 happy reviews that the model misread, not from unhappy customers.

## Files

| File | What it has |
|---|---|
| `src/explore.ipynb` | The full analysis, with results |
| `src/app.py` | Scores the reviews and saves the output |
| `data/raw/reviews.csv` | The 500 reviews |
| `data/processed/reviews_with_sentiment.csv` | The reviews with predicted stars, confidence and sentiment |

## Run it

```bash
pip install -r requirements.txt
python src/app.py
```

The first run downloads the model (about 670 MB). It is not stored in this repo.

To rerun the analysis, open `src/explore.ipynb` and choose **Run All**. The last section downloads a second model for comparison.

## Model

[`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment), pinned to one exact version in `src/app.py`. It predicts 1 to 5 stars: 1–2 is negative, 3 is neutral, 4–5 is positive.
