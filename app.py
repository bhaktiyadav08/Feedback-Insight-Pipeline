import pickle
import re
import nltk
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── Page Configuration & Styling ──────────────────────────
st.set_page_config(
    page_title="Sentiment Analytics Studio",
    page_icon="🧠",
    layout="centered"
)

# Custom injection to give it a dark, high-tech dashboard aesthetic
st.markdown("""
    <style>
    .main { background-color: #0f172a; color: #f8fafc; }
    h1 { font-family: 'Inter', sans-serif; font-weight: 700; letter-spacing: -0.02em; }
    .stTextArea textarea { background-color: #1e293b !important; color: #f8fafc !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 12px !important; }
    .stTextArea textarea:focus { border-color: #6366f1 !important; }
    div[data-testid="stMetricValue"] { font-size: 24px !important; font-weight: 700 !important; }
    </style>
""", unsafe_allow_html=True)

# ── Load Model and NLP Resources ─────────────────────────
@st.cache_resource
def load_resources():
    nltk.download('stopwords', quiet=True)
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    stop_words = set(stopwords.words('english'))
    negation_words = {"no", "not", "never", "neither", "nor", "dont", "doesnt", 
                      "didnt", "wasnt", "werent", "isnt", "arent", "wont", "wouldnt", "couldnt", "cant"}
    stop_words = stop_words - negation_words
    stemmer = PorterStemmer()
    return model, stop_words, stemmer

try:
    model, stop_words, stemmer = load_resources()
except FileNotFoundError:
    st.error("🚨 `model.pkl` not found! Please run your `training.py` script first to generate your trained model file.")
    st.stop()

# ── NLP Preprocessing Logic ──────────────────────────────
def preprocess_robust(text):
    text = text.lower()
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

def decision_to_proba(decision_scores):
    exp_scores = np.exp(decision_scores - np.max(decision_scores))
    return exp_scores / exp_scores.sum()

# ── Streamlit UI Render Layout ───────────────────────────
st.title("🧠 Sentiment Analytics Studio")
st.caption("Evaluate structural customer text feedback using our context-aware TF-IDF + Linear Support Vector Machine processing engine.")
st.write("---")

# Quick Testing Sandbox (Acts like your old chips buttons)
st.markdown("**⚡ Quick Testing Sandbox**")
col_btn1, col_btn2, col_btn3 = st.columns(3)

# Session state variable to hold the input box text dynamically
if "input_text" not in st.session_state:
    st.session_state.input_text = ""

if col_btn1.button("⭐ Great product"):
    st.session_state.input_text = "The product quality is amazing and delivery was super fast!"
if col_btn2.button("👎 Bad review"):
    st.session_state.input_text = "Worst experience ever. Completely broken on arrival."
if col_btn3.button("💬 Negative Context"):
    st.session_state.input_text = "i did not like this opinion"

# Core Input Form Component
user_input = st.text_area(
    label="Customer Feedback Input Window",
    value=st.session_state.input_text,
    placeholder="Type or paste your customer feedback review sample here...",
    height=140,
    key="text_box_input",
    label_visibility="collapsed"
)

# Live character counter indicator
st.caption(f"📏 {len(user_input)} characters")

if st.button("Run Classification Matrix", type="primary", use_container_width=True):
    if not user_input.strip():
        st.warning("Please enter some feedback text to run analytics.")
    else:
        # Run NLP prediction flow
        processed = preprocess_robust(user_input)
        label = model.predict([processed])[0]
        
        decision_scores = model.decision_function([processed])[0]
        proba = decision_to_proba(decision_scores)
        
        classes = model.classes_.tolist()
        confidence = {cls: p for cls, p in zip(classes, proba)}
        
        st.write("### 📊 Pipeline Verdict")
        
        # Present dynamic alert layouts based on structural labels
        if label == "Positive":
            st.success(f"**Verdict:** This text registers as **POSITIVE** (at {confidence['Positive']:.1%} confidence)")
        elif label == "Negative":
            st.error(f"**Verdict:** This text registers as **NEGATIVE** (at {confidence['Negative']:.1%} confidence)")
        else:
            st.info(f"**Verdict:** This text registers as **NEUTRAL** (at {confidence['Neutral']:.1%} confidence)")
            
        # Display smooth native confidence tracking progress metric bars
        st.write("#### Confidence Breakdown Matrices")
        
        col_pos, col_neu, col_neg = st.columns(3)
        col_pos.metric(label="🟢 Positive", value=f"{confidence['Positive']:.1%}")
        col_neu.metric(label="🔵 Neutral", value=f"{confidence['Neutral']:.1%}")
        col_neg.metric(label="🔴 Negative", value=f"{confidence['Negative']:.1%}")
        
        st.progress(float(confidence['Positive']), text="Positive Threshold Coverage")
        st.progress(float(confidence['Neutral']), text="Neutral Threshold Coverage")
        st.progress(float(confidence['Negative']), text="Negative Threshold Coverage")
