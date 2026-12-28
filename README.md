# VeriFact — Fake News Detector

A lightweight, offline-ready **Fake News Prediction Web Application** built with **FastAPI**, **scikit-learn**, and a responsive newsroom-inspired web interface. Designed for minimal storage footprint—no large datasets, no pretrained transformer models, and no NLTK corpus downloads.

## Features

- **Ultra-lightweight ML pipeline:** Uses regex-based text cleaning with a built-in English stopword list, `TfidfVectorizer` (unigrams + bigrams, `max_features=5000`), and automatic comparison between `LogisticRegression` and calibrated `LinearSVC`.
- **Self-contained dataset:** Automatically generates `dataset/sample_news.csv` (220 balanced, distinct Real & Fake articles, ~54 KB) if no custom dataset is provided.
- **Explainable predictions:** Returns `REAL`/`FAKE` verdict, confidence percentage, Real/Fake probability split, reading time stats, and the top 5–8 influencing words/phrases (`TF-IDF × model coefficient`).
- **Newsroom web UI:** Single-port responsive dashboard served by FastAPI with **Paste Sample** presets (Real & Fake), animated result reveal, signal chips, model telemetry snapshot, and `localStorage` recent checks history.
- **Storage-conscious:** Entire project, dataset, and trained model stay well under 1 MB (excluding the Python environment).

## Project Structure

```text
fake-news-detector/
├── app.py                  # FastAPI backend & REST API
├── train_model.py          # Dataset generator, model comparison & trainer
├── preprocess.py           # Lightweight offline regex text cleaning utilities
├── dataset/
│   └── sample_news.csv     # Auto-generated balanced dataset (220 rows)
├── model/
│   ├── tfidf_vectorizer.pkl
│   ├── model.pkl
│   └── metadata.json
├── static/
│   ├── index.html          # Main newsroom UI
│   ├── styles.css          # Custom editorial styling & animations
│   └── script.js           # API integration, history & UI logic
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Lightweight Dependencies

```bash
cd fake-news-detector
python3 -m pip install --no-cache-dir -r requirements.txt
```

### 2. Generate Dataset & Train the Model

```bash
python3 train_model.py
```

This creates `dataset/sample_news.csv` (if missing), compares `LogisticRegression` vs `Calibrated LinearSVC`, prints full evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, 5-fold CV), and saves the best model into `model/`.

### 3. Run the Web Application

```bash
uvicorn app:app --reload
```

Open **http://127.0.0.1:8000** in your browser. If `model/` artifacts are missing at startup, `app.py` automatically runs `train_model.py`.

## API Reference

### `GET /api/health`
Returns server status, model name, evaluation metrics, vocabulary size, and saved model size.

### `POST /api/predict`
Request body:
```json
{
  "title": "Central Bank Holds Benchmark Interest Rate Steady",
  "text": "Policymakers voted unanimously to keep borrowing costs unchanged amid moderating inflation..."
}
```

Response:
```json
{
  "prediction": "REAL",
  "confidence": 68.4,
  "probabilities": { "real": 68.4, "fake": 31.6 },
  "top_keywords": [
    { "word": "central bank", "direction": "REAL", "score": 0.1421, "contribution": 0.1421 }
  ],
  "word_count": 21,
  "read_time_sec": 7,
  "cleaned_token_count": 16,
  "model_name": "LogisticRegression"
}
```

## Using Your Own Dataset (Optional)

To train on a larger real-world dataset later:
1. Place a CSV file at `dataset/news.csv` (git-ignored by default).
2. Include a `label` column (`REAL`/`FAKE`, `true`/`false`, or `1`/`0`) and a `text` (or `content`/`article`/`body`) column. An optional `title` (or `headline`) column is also supported.
3. Re-run `python3 train_model.py` and restart Uvicorn.

> **Note:** Built-in evaluation metrics reflect the curated 220-article starter dataset (`sample_news.csv`). For real-world fact-checking accuracy, retrain on a larger labeled news corpus and always verify important claims with primary sources.
