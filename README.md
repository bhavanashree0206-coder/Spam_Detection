# SMS Spam Message Detection (Machine Learning + Streamlit)

A beginner-friendly **Spam Message Detection** web application built with **Python**, **Natural Language Processing (NLP)**, **TF-IDF Vectorization**, **Multinomial Naive Bayes**, and **Streamlit**.

The model is trained completely **from scratch** on the official **SMS Spam Collection Dataset** from the UCI Machine Learning Repository (no pretrained AI models are used).

---

## Features

- Classifies any text/SMS message as **Spam** or **Not Spam (Ham)**
- Clean, modern **Streamlit** web interface
  - **Spam** results highlighted in **red**
  - **Not Spam (Ham)** results highlighted in **green**
- Displays **Model Accuracy**, **Spam Precision**, **Spam Recall**, and **F1-Score**
- Shows **Spam vs. Not Spam probability bars**
- Includes **Try Spam Example** and **Try Not Spam Example** buttons
- Expandable **NLP Preprocessing Walkthrough** so beginners can see how raw text is cleaned
- Expandable **Confusion Matrix & Top Learned Words** panel
- Organized, modular code across separate files

---

## Project Structure

```text
Spam_Detection/
├── data/
│   ├── SMSSpamCollection       # UCI SMS Spam Collection Dataset (5,572 messages)
│   └── readme                  # Original dataset documentation
├── models/                     # Created when you run train_model.py
│   ├── spam_model.pkl          # Trained Multinomial Naive Bayes model
│   ├── tfidf_vectorizer.pkl    # Fitted TF-IDF Vectorizer
│   └── model_metrics.json      # Accuracy, confusion matrix & top words
├── preprocessing.py            # NLP text cleaning & normalization functions
├── train_model.py              # Loads data, trains & evaluates model, saves artifacts
├── predict.py                  # Loads saved model & predicts single messages
├── app.py                      # Streamlit web application
├── requirements.txt            # Python package dependencies
└── README.md                   # Setup instructions & beginner guide
```

---

## How the Machine Learning Pipeline Works

1. **Load Dataset (`train_model.py`)**
   Loads the SMS Spam Collection dataset (`data/SMSSpamCollection`, tab-separated; also supports Kaggle's `data/spam.csv`). Removes exact duplicate messages so the test score fairly measures unseen messages.

2. **NLP Text Preprocessing (`preprocessing.py`)**
   - Converts text to **lowercase** (`FREE` → `free`)
   - Replaces URLs (`urltoken`), email addresses (`emailtoken`), currency symbols (`moneytoken`), and standalone numbers (`numbertoken`) so the model learns useful spam patterns
   - Removes punctuation and extra spaces
   - Removes common English stopwords (while keeping helpful SMS words like `call`, `now`, `no`, `not`)

3. **TF-IDF Vectorization (`train_model.py`)**
   Converts each cleaned message into numerical features using **Term Frequency–Inverse Document Frequency (TF-IDF)** with both single words (unigrams) and two-word phrases (bigrams). Important words get higher scores; words that appear everywhere get lower scores.

4. **Train Multinomial Naive Bayes (`train_model.py`)**
   Trains a **Multinomial Naive Bayes** classifier (`MultinomialNB`) on 80% of the data and tests it on the remaining 20% unseen messages.

5. **Web Prediction (`app.py` + `predict.py`)**
   Takes a message typed or pasted by the user, applies the exact same preprocessing and saved TF-IDF vectorizer, predicts **Spam** or **Not Spam (Ham)**, and displays the probability scores clearly.

---

## Setup Instructions

### 1. Open the project folder in a terminal

```powershell
cd path\to\Spam_Detection
```

### 2. (Recommended) Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

This prints accuracy, precision, recall, F1-score, and the confusion matrix, and saves the trained model files inside `models/`.

*(Optional)* You can test predictions in the terminal:
```bash
python predict.py
```

### 5. Run the Streamlit web app

```bash
streamlit run app.py
```

Your browser will automatically open `http://localhost:8501`.

---

## Using Kaggle's `spam.csv` Instead (Optional)

The official UCI dataset is already included in `data/SMSSpamCollection`. If you prefer to use Kaggle's `spam.csv`, place it at `data/spam.csv` and delete/rename `data/SMSSpamCollection`, then re-run `python train_model.py`.

---

## Troubleshooting

- **"No trained model found yet!"** → Run `python train_model.py` first (or click **Train Model Now** inside the app).
- **PowerShell activation error** → Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate the virtual environment again.
- **Wrong `streamlit` version (`width="stretch"` error)** → Upgrade Streamlit using `pip install --upgrade streamlit` (version 1.50+ is listed in `requirements.txt`).

---

## Dataset Attribution

SMS Spam Collection Dataset — Tiago A. Almeida & José María Gómez Hidalgo, [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
