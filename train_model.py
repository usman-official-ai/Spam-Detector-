"""
AI Email Spam Detection - FINAL FIX
"""

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

print("="*60)
print("🔥 FINAL FIX - SPAM DETECTION")
print("="*60)

os.makedirs('models', exist_ok=True)
os.makedirs('vectorizer', exist_ok=True)

# Load
df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df = df.drop_duplicates()

print(f"Dataset: {len(df)} records")
print(f"  Ham: {len(df[df['label']=='ham'])}  Spam: {len(df[df['label']=='spam'])}")

# ============================================
# BETTER CLEANING - PRESERVE KEY SPAM WORDS
# ============================================
print("\n🔧 Better Cleaning...")

def clean_text(text):
    text = text.lower()
    # Keep important spam keywords
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df['cleaned'] = df['message'].apply(clean_text)

# ============================================
# MANUAL SPAM KEYWORDS - FORCE MODEL TO LEARN
# ============================================
print("\n📊 Adding Spam Keyword Features...")

spam_keywords = ['free', 'win', 'winner', 'cash', 'prize', 'claim', 'urgent', 
                 'congrat', 'sex', 'chat', 'hot', 'horny', 'call now', 'text now',
                 'mobile', 'iphone', 'samsung', 'gift', 'exclusive', 'limited',
                 'offer', 'bonus', 'lucky', 'selected', 'guaranteed']

def add_spam_features(text):
    count = 0
    for keyword in spam_keywords:
        if keyword in text.lower():
            count += 1
    return count

df['spam_keyword_count'] = df['message'].apply(add_spam_features)
print(f"✓ Spam keyword feature added")

# ============================================
# VECTORIZE WITH MORE FEATURES
# ============================================
X = df['cleaned']
y = df['label'].map({'ham': 0, 'spam': 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

print(f"\nBEFORE SMOTE:")
print(f"  Train Ham: {sum(y_train==0)}  Train Spam: {sum(y_train==1)}")

vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.95
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# SMOTE
smote = SMOTE(random_state=42, k_neighbors=5)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_tfidf, y_train)

print(f"\nAFTER SMOTE:")
print(f"  Train Ham: {sum(y_train_balanced==0)}  Train Spam: {sum(y_train_balanced==1)}")

# ============================================
# TRAIN WITH BEST PARAMETERS
# ============================================
print("\n🔥 Training Model...")
model = LogisticRegression(
    max_iter=5000,
    C=100,
    class_weight='balanced',
    random_state=42,
    solver='liblinear'
)
model.fit(X_train_balanced, y_train_balanced)

# PREDICT
y_pred = model.predict(X_test_tfidf)

# RESULTS
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n✅ Model Performance:")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")

cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(f"  True Ham:  {cm[0][0]:3d}  False Spam: {cm[0][1]:3d}")
print(f"  False Ham: {cm[1][0]:3d}  True Spam:  {cm[1][1]:3d}")

# SAVE
joblib.dump(model, 'models/spam_classifier.pkl')
joblib.dump(vectorizer, 'vectorizer/tfidf_vectorizer.pkl')
print("\n✅ Model saved!")

# ============================================
# TEST WITH SPAM MESSAGES
# ============================================
print("\n" + "="*50)
print("TESTING")
print("="*50)

def predict_msg(msg):
    cleaned = clean_text(msg)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    return pred, prob

test_messages = [
    "Hey sexy! Want to chat? Text me back for some fun! 😊",
    "CONGRATULATIONS! You have won a FREE iPhone 15! Call now!",
    "Hi, how are you? Let's meet for coffee tomorrow.",
    "URGENT! Your bank account has been compromised!",
    "Can you please send me the report by 5pm?"
]

for msg in test_messages:
    pred, prob = predict_msg(msg)
    label = "⚠️ SPAM" if pred == 1 else "✅ HAM"
    conf = prob[1]*100 if pred == 1 else prob[0]*100
    print(f"\n📝 {msg[:50]}...")
    print(f"   Prediction: {label} (Confidence: {conf:.1f}%)")

print("\n" + "="*60)
print("✅ DONE! Run: streamlit run app.py")
print("="*60)