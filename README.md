# 🧠 Sentiment Analytics Studio

A context-aware, end-to-end Sentiment Analysis application built using **Python**, **scikit-learn**, **NLTK**, and **Streamlit**. The system evaluates customer text feedback and classifies intents into **Positive**, **Neutral**, or **Negative** states using an optimized text processing pipeline paired with a **Linear Support Vector Machine (SVM)**.

---

## ✨ Features
*   **Contextual Negation Lookahead:** Custom-engineered text processor that detects raw contractions (`didnt`, `cant`, `dont`) and applies a moving lookahead scope (`_NOT`) until sentence boundaries are broken by logical punctuation marks (`?`, `!`).
*   **Balanced Data Architecture:** Built using clean semantic pooling over NLTK datasets to prevent minority class vocabulary starvation and ensure high recall for negative reviews.
*   **Production Dashboard UI:** Zero-HTML modern layout utilizing Streamlit for instant classification runs, interactive testing sandboxes, and active visual character trackers.
*   **Hyperplane Distance Normalization:** Uses custom numerical Softmax conversion logic over LinearSVM boundary decision scores to return accurate confidence matrices.

---

## 🛠️ Architecture & Pipeline Strategy

1. **Text Standardization:** Converts inputs to lowercase and normalizes conversational shorthand variations (e.g., `didnt` → `not`, `n't` → `not`).
2. **Context Window Expansion:** Maps negation flags sequentially down multi-word clauses. For example:
   * *Input:* `"the quality is not good"`
   * *Engine Output:* `"qualiti_NOT good_NOT"`
3. **Feature Engineering:** `TfidfVectorizer` set with sub-linear frequency scaling and an n-gram configuration range of `(1, 2)` to extract deep bigram feature sets.
4. **Classification Boundary:** `LinearSVC` optimized with explicit balanced structural class weights to guarantee boundary separation on rare text signals.

---

## 📂 Repository Structure

```text
├── app.py               # Main Streamlit Application UI & Backend Engine
├── training.py          # Dataset Loader, NLP Pipeline Compiler, & Model Exporter
├── model.pkl            # Serialized Pipeline Model Object (Git Ignored after generation)
└── requirements.txt     # Global Application Dependencies
```

---

## ⚙️ Installation & Deployment

### 1. Clone the Workspace
```bash
git clone https://github.com
cd YOUR_REPO_NAME
```

### 2. Configure Dependencies
Ensure you have Python installed, then execute:
```bash
pip install -r requirements.txt
```
*(If your project does not have a `requirements.txt` yet, install via: `pip install streamlit scikit-learn nltk numpy pandas`)*

### 3. Compile the Pipeline Model
Run the model compilation script to download necessary linguistic resources, build the text matrices, and export your serialized object:
```bash
python training.py
```

### 4. Boot Up the Dashboard Studio
Start the interactive Streamlit environment. Do **not** use the traditional `python app.py` command:
```bash
streamlit run app.py
```
The application will spin up a local network address and launch automatically inside a browser tab at `http://localhost:8501`.

---

## 📊 Evaluation Metrics (Pure Balanced Corpus)
The engine produces highly consistent predictive weights across text features:

```text
              precision    recall  f1-score   support

    Negative       0.84      0.82      0.83      1000
     Neutral       0.81      0.79      0.80      1000
    Positive       0.86      0.90      0.88      1000

    accuracy                           0.84      3000
```
