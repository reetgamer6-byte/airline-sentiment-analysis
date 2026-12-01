# Airline Customer Sentiment Analysis using NLP

## Project objective

This project classifies airline customer feedback as **Positive**, **Negative**, or **Neutral**. It uses Natural Language Processing for text cleaning, tokenization, stopword filtering, and TF-IDF feature extraction. Logistic Regression is the sentiment classification model.

## Dataset

- **Name:** Twitter US Airline Sentiment
- **Original source:** CrowdFlower / Figure Eight public dataset, available on [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment)
- **Content:** 14,640 labelled tweets about six US airlines, collected in February 2015.
- **Required file:** `data/Tweets.csv`

The dataset contains the required fields `airline_sentiment`, `text`, and `airline`.

## Methodology

1. Load and explore the labelled dataset.
2. Check missing values and exact duplicate records.
3. Lowercase text and remove URLs, mentions, punctuation, and numbers.
4. Tokenize with NLTK and filter English stopwords while keeping negation words.
5. Convert cleaned text into TF-IDF unigram and bigram features.
6. Split data into 80% training and 20% testing data.
7. Train a Logistic Regression sentiment classifier.
8. Evaluate using Accuracy, Precision, Recall, F1-score, and a Confusion Matrix.
9. Save the model and TF-IDF vectorizer in `models/`.
10. Use the Streamlit interface to predict sentiment for custom feedback.

## Feedback tracking

The app accepts and records only feedback that contains airline/travel-service keywords (for example, flight, baggage, cabin, delay, boarding, or airline). Unrelated messages are neither analyzed nor stored.

Each valid case is stored locally in `data/airline_feedback_records.xlsx`. The workbook contains a master `All_Feedback` sheet, date-wise `Daily_Summary`, airline-wise `Airline_Summary`, and an individual sheet for each airline that receives feedback. A case can include the route, flight number, travel schedule, cabin class, and seat number. Customer name, email, and phone are optional and are stored only after the user gives consent. Do not enter PNR, passwords, payment data, Aadhaar, or passport details.

## Project structure

```text
Airline_Customer_Sentiment_Analysis_using_NLP_VSCODE/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/
│   └── Tweets.csv
└── models/
    ├── sentiment_model.joblib
    ├── tfidf_vectorizer.joblib
    ├── metrics.json
    └── confusion_matrix.png
```

## Setup and run

Open the project folder in VS Code and run these commands in its terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
streamlit run app.py
```

After the last command, open the local address shown in the terminal, normally `http://localhost:8501`.

## Deploy on Render

1. Push this project to a GitHub repository. Keep `data/Tweets.csv` and all four saved files in `models/` in the repository.
2. In Render, create a **New Web Service** and connect that GitHub repository.
3. Render detects `render.yaml`. If entering settings manually, use build command `pip install -r requirements.txt` and start command `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`.
4. After deployment, Render provides a public URL that anyone can open.

## Viva explanation

| Component | Purpose |
|---|---|
| NLP preprocessing | Cleans raw feedback and produces meaningful tokens. |
| TF-IDF | Converts each text message to numerical feature values. |
| Logistic Regression | Learns from labelled feedback and predicts one sentiment class. |
| Streamlit | Provides an interactive interface for custom feedback. |
