import nltk
import pickle
import re
import random
import pandas as pd
from nltk.corpus import stopwords, twitter_samples
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── Download Dataset Resources ────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('twitter_samples', quiet=True)

print("Loading built-in NLTK Twitter dataset...")
# Twitter corpus naturally isolates sentiments
pos_tweets = twitter_samples.strings('positive_tweets.json')
neg_tweets = twitter_samples.strings('negative_tweets.json')
neutral_tweets = twitter_samples.strings('tweets.20150430-223406.json')

# Sample evenly to build a perfectly balanced dataset automatically
dataset_size = min(len(pos_tweets), len(neg_tweets), len(neutral_tweets))

data = []
for t in random.sample(pos_tweets, dataset_size):
    data.append({'text': t, 'label': 'Positive'})
for t in random.sample(neg_tweets, dataset_size):
    data.append({'text': t, 'label': 'Negative'})
for t in random.sample(neutral_tweets, dataset_size):
    data.append({'text': t, 'label': 'Neutral'})

df = pd.DataFrame(data)
print(f"Dataset compiled successfully. Rows per class: {dataset_size} (Total: {len(df)})")

# ── Robust Preprocessing Pipeline ──────────────────────
stop_words = set(stopwords.words('english'))
negation_words = {"no", "not", "never", "neither", "nor", "dont", "doesnt", 
                  "didnt", "wasnt", "werent", "isnt", "arent", "wont", "wouldnt", "couldnt", "cant"}
stop_words = stop_words - negation_words
stemmer = PorterStemmer()

def preprocess_robust(text):
    text = text.lower()
    # Strip twitter handles and URLs to keep text clean
    text = re.sub(r"http\S+|@\S+", "", text)
    text = re.sub(r"\b(didnt|dont|doesnt|wasnt|werent|isnt|arent|wont|wouldnt|couldnt|cant)\b", "not", text)
    text = re.sub(r"n't", " not", text)
    text = re.sub(r"'s", " is", text)
    
    words = re.findall(r'\b\w+\b|[!?]', text)
    
    transformed = []
    negate = False
    for word in words:
        if word in ['?', '!']:
            negate = False  
            continue
        if word in ["not", "no", "never", "barely", "hardly"]:
            negate = True
            continue  
        if negate:
            transformed.append(f"{word}_NOT")
        else:
            transformed.append(word)
            
    cleaned_tokens = []
    for token in transformed:
        if token.endswith('_NOT'):
            root = token.replace('_NOT', '')
            if root not in stop_words:
                cleaned_tokens.append(f"{stemmer.stem(root)}_NOT")
        else:
            if token not in stop_words:
                cleaned_tokens.append(stemmer.stem(token))
                
    return ' '.join(cleaned_tokens)

print("Cleaning text structures...")
df['cleaned'] = df['text'].apply(preprocess_robust)

# ── Train / Test Split ─────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['cleaned'], df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

# ── Linear SVM Pipeline ─────────────────────────────────
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, min_df=2)),
    ('clf', LinearSVC(class_weight='balanced', random_state=42, C=0.5, max_iter=10000))
])

print("Training Linear Support Vector Machine...")
pipeline.fit(X_train, y_train)

print("\nClassification Report:")
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

with open('model.pkl', 'wb') as f:
    pickle.dump(pipeline, f)
print("\nPure NLTK corpus model saved to model.pkl")
