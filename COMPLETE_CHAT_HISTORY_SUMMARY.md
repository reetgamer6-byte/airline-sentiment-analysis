# Complete Project & Chat History Summary
**Project Title:** Airline Customer Sentiment Analysis Using NLP and Machine Learning  
**Active Project Folder:** `c:\Users\reet_06\OneDrive\Desktop\AI PROJECTS\Airline_Customer_Sentiment_Analysis_using_NLP_VSCODE`  
**Backup Archive:** `c:\Users\reet_06\OneDrive\Desktop\AI PROJECTS\Airline_Customer_Sentiment_Final_Backup.zip`

---

## 1. Chronological Timeline of Everything Done in This Chat

1. **Initial Project Build (`Airline_Customer_Sentiment_Analysis_using_NLP/`):**
   - Set up Python virtual environment, installed `pandas`, `numpy`, `nltk`, `scikit-learn`, `streamlit`, `matplotlib`, `seaborn`, `joblib`.
   - Downloaded genuine **Twitter US Airline Sentiment** dataset (`data/Tweets.csv`, 14,640 rows).
   - Built initial `train.py`, `app.py`, `requirements.txt`, `README.md`, `VIVA_GUIDE.md`, and ChatGPT export bundle (`Airline_Sentiment_Project_For_ChatGPT.zip` + `CHATGPT_COPY_PASTE.txt`).

2. **Switched to Final Workspace (`Airline_Customer_Sentiment_Analysis_using_NLP_VSCODE/`):**
   - Tested and launched `VSCODE/app.py` with its `.venv`, `train.py`, `assets/airline-hero.png`, `data/Tweets.csv`, and Excel tracking (`data/airline_feedback_records.xlsx`).

3. **UI & Theme Upgrade (Eye-Catching Dark Aviation Website):**
   - Created `.streamlit/config.toml` (`base = "dark"`, `#050b18` dark navy, `#38bdf8` sky-cyan).
   - Styled `app.py` with fixed twilight aviation background (`assets/airline-hero.png`), glassmorphic main container, glowing hero badge, metric cards, and gradient primary buttons.
   - Fixed the raw `<section class="hero">` HTML display bug (caused by 4-space Markdown indentation).

4. **Public vs. Developer Access & Security:**
   - Restricted public visitors to **Analyze feedback** and **Care dashboard** (aggregate KPIs + charts only — **0 individual case rows/feedbacks** exposed publicly).
   - Locked **Case records (Dev)** and **Model performance (Dev)** behind sidebar passcode authentication (`ADMIN_PASSCODE` env var with `hmac.compare_digest`).
   - Removed all default passcode hints from the UI so no password is ever visible on screen.

5. **Strict Input Validation (`validate_submission`):**
   - Blocked invalid/empty `From` & `To` cities, `From == To`, invalid flight numbers, out-of-range travel dates, invalid seat numbers, short/gibberish/spam/non-airline feedback, duplicate entries, and invalid customer name/email/phone or missing consent.

6. **Excel Grouping, Sheet Viewer & Per-Group-Feed Delete + Resolution Alerts:**
   - Added Excel summary sheets: `All_Feedback`, `Daily_Summary`, `Airline_Summary`, `Cabin_Summary`, `Route_Summary`, `Resolution_Log`, plus per-airline sheets.
   - Added **Grouped Case Feeds** (Date-wise, Airline-wise, Cabin Class-wise, Route-wise, Date+Airline, Date+Cabin+Place) in the last section of **Case records (Dev)** with per-group-feed **Mark Fixed, Notify & Delete**.
   - Added `send_resolution_notification()` using `smtplib` (`"Your problem has been resolved"`) when `SMTP_HOST`, `SMTP_USER`, `SMTP_PASS` are configured, plus `mailto:` fallback and `Resolution_Log` audit trail.

7. **Render Deployment Preparation:**
   - Updated `render.yaml` with env variable placeholders (`ADMIN_PASSCODE`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM`).
   - Added `.env.example` and updated `.gitignore` (tracking `.streamlit/config.toml`, ignoring `.env`, `.streamlit/secrets.toml`, local Excel files, and `.venv`).

8. **College PowerPoint Presentations (Mandatory 12-Slide Structure):**
   - Built `Airline_Sentiment_Analysis_Presentation_Visual.pptx` (12 slides, dark aviation theme, minimal text, custom diagrams/charts on every slide):
     - **Slide 1:** Title + `airline-hero.png` + **Student Group** (Mannmit Mohanta `108250600123`, Krrish Sen, Deepankar Verma, Aman Kumar, Ayush Routh) + **Teacher Guidance & Mentor** placeholders.
     - **Slides 2–5, 7–9, 11–12:** Custom graphic flowcharts, hub-and-spoke diagrams, layered stack, and roadmap visuals.
     - **Slide 6:** KPI strip + Class Distribution Bar Chart + 80/20 Train/Test Donut Chart.
     - **Slide 10:** 4 KPI tiles + Per-Class Precision/Recall/F1 Bar Chart + Confusion Matrix heatmap.

9. **Saved Backup:**
   - Created `Airline_Customer_Sentiment_Final_Backup.zip` (~6.7 MB, 18 core project files, excluding `.venv` and `__pycache__`).

---

## 2. Final Project Numbers (`VSCODE/models/metrics.json`)

- **Dataset:** `data/Tweets.csv` — **14,640** raw rows → **188** duplicates removed → **14,406** usable records
- **Class Distribution:** Negative **9,078** (63.0%) | Neutral **3,036** (21.1%) | Positive **2,292** (15.9%)
- **Train / Test Split:** **11,524** training (80%) / **2,882** testing (20%), stratified
- **TF-IDF Vocabulary:** **5,000** unigram + bigram features
- **Model:** `LogisticRegression(max_iter=1000, random_state=42)`
- **Test Set Metrics (2,882 samples):**
  - **Accuracy:** **79.11%**
  - **Weighted Precision:** **78.53%**
  - **Weighted Recall:** **79.11%**
  - **Weighted F1-Score:** **77.76%**
  - **Per-Class:** Negative (P `0.80`, R `0.94`, F1 `0.86`) | Neutral (P `0.69`, R `0.46`, F1 `0.55`) | Positive (P `0.85`, R `0.64`, F1 `0.73`)

---

## 3. Code Breakdown (Major vs. Minor + NLP vs. ML)

- **Major Part (NLP + ML Core):**
  - **NLP (Text → Numbers):** Lowercasing & regex cleaning + `nltk.tokenize.wordpunct_tokenize` + `ENGLISH_STOP_WORDS` (keeping `not`, `no`, `nor`, `never`) + `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` (`train.py`).
  - **ML (Prediction):** `train_test_split` + `LogisticRegression` training & evaluation + `model.predict()` / `model.predict_proba()` (`train.py` lines 112–118, `app.py` lines 696–697).
- **Minor / Supporting Part:**
  - Strict form validation (`validate_submission`), Excel workbook sync (`openpyxl`), passcode-gated Developer UI (`render_developer_sidebar`), SMTP resolution alerts (`send_resolution_notification`), dark theme styling.

---

## 4. Viva Survival Cheat Sheet (Simple, Zero-Math Answers)

1. **4-Step Story:** Clean text (`clean_and_tokenize`) → Score words (`TF-IDF`) → Predict % (`Logistic Regression`) → Test on 20% unseen data (`79.11%` accuracy).
2. **Why not Deep Learning (LSTM / BERT)?** Dataset is short tweets (`14,406` rows) and app needs fast CPU inference without a GPU. TF-IDF + Logistic Regression trains in seconds, gives `79.11%` accuracy, and is easy to interpret.
3. **What is Overfitting & how was it prevented?** Memorizing instead of learning; prevented via `80/20` stratified split, 5,000-feature cap, and fitting TF-IDF only on training data (no data leakage).
4. **Why is Neutral recall lower (46%) than Negative (94%)?** Class imbalance (63% of tweets are Negative) + neutral text lacks strong emotional keywords.
5. **Precision vs. Recall vs. F1:**
   - **Precision (`78.53%`):** When model predicts a class, how often it is right.
   - **Recall (`79.11%`):** Out of all true cases of a class, how many the model caught.
   - **F1-Score (`77.76%`):** Balanced harmonic mean of Precision and Recall.

---

## 5. Commands to Run Anytime

```powershell
cd "c:\Users\reet_06\OneDrive\Desktop\AI PROJECTS\Airline_Customer_Sentiment_Analysis_using_NLP_VSCODE"

# Retrain model (optional, already trained in models/)
.\.venv\Scripts\python.exe train.py

# Launch Streamlit web app
.\.venv\Scripts\streamlit.exe run app.py
```
