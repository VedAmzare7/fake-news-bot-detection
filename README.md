# Fake News & Bot Detection Platform

![Python](https://img.shields.io/badge/Python-3.10-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange) ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow) ![Flask](https://img.shields.io/badge/Deployed-Flask-green)

An end-to-end Natural Language Processing system that detects fake news and bot-generated content using a Bidirectional LSTM and fine-tuned BERT model. Deployed as a REST API using Flask.

---

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| TF-IDF + Logistic Regression (Baseline) | 73% | 0.73 | 0.79 |
| BiLSTM | 86% | 0.85 | 0.89 |
| Fine-tuned BERT (Final) | **92%** | **0.91** | **0.94** |

---

## Project Structure

```
fake-news-bot-detection/
│
├── data/
│   └── news_dataset.csv          # Labeled dataset (40K records)
│
├── notebooks/
│   ├── 01_EDA.ipynb              # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb    # Text cleaning, tokenization
│   ├── 03_BiLSTM_Model.ipynb     # BiLSTM training & evaluation
│   └── 04_BERT_Finetuning.ipynb  # BERT fine-tuning & evaluation
│
├── app/
│   ├── app.py                    # Flask REST API
│   └── model/                    # Saved model weights
│
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Data Preprocessing
- Removed HTML tags, special characters, and stopwords using NLTK
- Applied tokenization and padding for LSTM input
- Used BERT tokenizer (`bert-base-uncased`) for transformer input

### 2. Model 1 — Bidirectional LSTM
- Embedding layer (Word2Vec pretrained, 100-dim)
- BiLSTM layer (128 units, dropout 0.3)
- Dense output layer with sigmoid activation
- Trained for 10 epochs, batch size 64

### 3. Model 2 — Fine-tuned BERT
- Base model: `bert-base-uncased` from HuggingFace
- Added classification head (Dense 768 → 2)
- Fine-tuned for 3 epochs, learning rate 2e-5
- Best checkpoint saved using `ModelCheckpoint`

### 4. Deployment
- Flask REST API accepts POST request with `{"text": "your news here"}`
- Returns `{"label": "FAKE", "confidence": 0.94}`

---

## Setup & Run

```bash
# Clone the repo
git clone https://github.com/vedantamzare/fake-news-bot-detection.git
cd fake-news-bot-detection

# Install dependencies
pip install -r requirements.txt

# Run the Flask API
python app/app.py

# Test the API
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Scientists discover cure for all diseases overnight"}'
```

---

## Tech Stack

- **Language:** Python 3.10
- **Deep Learning:** TensorFlow 2.x, Keras
- **NLP:** HuggingFace Transformers, NLTK, Word2Vec
- **Deployment:** Flask
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn

---

## Dataset

Used a publicly available labeled dataset of 40,000 news articles (real vs. fake) sourced from Kaggle's Fake News dataset. Labels: `REAL` / `FAKE`.

---

## Author

**Vedant Anil Amzare**
- LinkedIn: [linkedin.com/in/vedant-amzare-949a45235](https://linkedin.com/in/vedant-amzare-949a45235)
- Email: vvedantamzare@gmail.com
