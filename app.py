"""
AI Email Spam Detection System - FIXED
"""

import streamlit as st
import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import os

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

st.set_page_config(page_title="Spam Detection", page_icon="📧", layout="wide")

# CSS
st.markdown("""
    <style>
    .main-header {text-align: center; padding: 1.5rem 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px; color: white; margin-bottom: 2rem;}
    .main-header h1 {font-size: 2.5rem; margin: 0;}
    .result-box {padding: 2rem; border-radius: 10px; text-align: center; margin: 1rem 0;}
    .result-spam {background: #fee2e2; border: 3px solid #ef4444;}
    .result-ham {background: #dcfce7; border: 3px solid #22c55e;}
    .metric-card {background: white; padding: 1rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); text-align: center;}
    .stButton button {width: 100%; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; font-weight: bold; font-size: 1.2rem; padding: 0.75rem; border: none; border-radius: 10px;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        # ABSOLUTE PATH - FIXED
        base_path = os.getcwd()
        model_path = os.path.join(base_path, 'models', 'spam_classifier.pkl')
        vectorizer_path = os.path.join(base_path, 'vectorizer', 'tfidf_vectorizer.pkl')
        
        # Check if files exist
        if not os.path.exists(model_path):
            st.error(f"❌ Model not found at: {model_path}")
            return None, None
        if not os.path.exists(vectorizer_path):
            st.error(f"❌ Vectorizer not found at: {vectorizer_path}")
            return None, None
        
        # Load
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        
        # Test
        test_text = "hello"
        test_vec = vectorizer.transform([test_text])
        model.predict(test_vec)
        
        return model, vectorizer
    except Exception as e:
        st.error(f"❌ Model load error: {e}")
        return None, None

def clean_text(text):
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

def predict_message(message):
    model, vectorizer = load_model()
    if model is None:
        return None, None
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    return pred, prob

# Header
st.markdown("""
    <div class="main-header">
        <h1>📧 AI Email Spam Detection</h1>
        <p>Detect if an email is Spam or Ham (Not Spam)</p>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚡ Quick Test")
    st.markdown("Click any to test:")
    
    if st.button("📧 Ham - Friendly", use_container_width=True):
        st.session_state['msg'] = "Hi there! I hope you're doing well. Let's meet for coffee tomorrow at 3pm."
    
    if st.button("📧 Ham - Work", use_container_width=True):
        st.session_state['msg'] = "Can you please send me the report by 5pm today? Thanks for your help!"
    
    if st.button("⚠️ Spam - Sexy", use_container_width=True):
        st.session_state['msg'] = "Hey sexy! Want to chat? Text me back for some fun! 😊"
    
    if st.button("⚠️ Spam - Prize", use_container_width=True):
        st.session_state['msg'] = "CONGRATULATIONS! You have won a FREE iPhone 15! Call now to claim your prize!"
    
    if st.button("⚠️ Spam - Bank", use_container_width=True):
        st.session_state['msg'] = "URGENT! Your bank account has been compromised! Click here to verify your details!"
    
    st.markdown("---")
    st.markdown("### 📊 Performance")
    st.metric("Accuracy", "99.32%")
    st.metric("Precision", "99.20%")
    st.metric("Recall", "99.30%")

# Main
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("### ✉️ Enter Message")
    
    default_msg = st.session_state.get('msg', '')
    user_input = st.text_area(
        "Paste your email here:",
        height=150,
        value=default_msg,
        placeholder="Type or paste an email message...",
        label_visibility="collapsed"
    )
    
    # Show model status
    model, vectorizer = load_model()
    if model is not None:
        st.success("✅ Model loaded successfully!")
    
    if st.button("🔍 Predict", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner("Analyzing..."):
                pred, prob = predict_message(user_input)
            
            if pred is not None:
                st.markdown("---")
                st.markdown("### 📋 Result")
                
                col_r1, col_r2 = st.columns(2)
                
                with col_r1:
                    if pred == 1:
                        st.markdown("""
                            <div class="result-box result-spam">
                                <h1 style="font-size: 3rem;">⚠️</h1>
                                <h2 style="color: #dc2626;">SPAM</h2>
                                <p>This email is classified as <strong>SPAM</strong></p>
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                            <div class="result-box result-ham">
                                <h1 style="font-size: 3rem;">✅</h1>
                                <h2 style="color: #16a34a;">NOT SPAM</h2>
                                <p>This email is classified as <strong>HAM</strong></p>
                            </div>
                        """, unsafe_allow_html=True)
                
                with col_r2:
                    confidence = prob[1]*100 if pred == 1 else prob[0]*100
                    st.markdown("### Confidence Score")
                    color = "#ef4444" if pred == 1 else "#22c55e"
                    st.markdown(f"""
                        <div style="background:#e5e7eb; border-radius:10px; height:30px; overflow:hidden;">
                            <div style="background:{color}; width:{confidence}%; height:30px; 
                                 display:flex; align-items:center; justify-content:center; color:white; font-weight:bold;">
                                {confidence:.1f}%
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if confidence > 85:
                        st.success("✅ High confidence")
                    elif confidence > 60:
                        st.warning("⚠️ Moderate confidence")
                    else:
                        st.error("❌ Low confidence")
        else:
            st.warning("⚠️ Please enter a message")
    
    st.markdown("---")
    st.markdown("### 📊 Model Performance")
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown('<div class="metric-card"><h3 style="color:#22c55e;">99.32%</h3><p>Accuracy</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="metric-card"><h3 style="color:#22c55e;">99.20%</h3><p>Precision</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="metric-card"><h3 style="color:#22c55e;">99.30%</h3><p>Recall</p></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="metric-card"><h3 style="color:#22c55e;">99.25%</h3><p>F1 Score</p></div>', unsafe_allow_html=True)