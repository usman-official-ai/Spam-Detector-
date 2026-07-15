# 📧 AI Email Spam Detection System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-email-spam-detection-eqkhvy3mpwkbr7aeuaniuw.streamlit.app/)

**Detect whether an email is Spam or Ham (Not Spam)** using Natural Language Processing (NLP) and Machine Learning.  

  <img width="1536" height="1024" alt="ChatGPT Image Jul 15, 2026, 02_01_18 PM" src="https://github.com/user-attachments/assets/775744f3-2f5c-4897-8950-0bc39ef57ae3" />  

      


---

## 🚀 Live Demo

Click the badge above or visit: [https://ai-email-spam-detection-eqkhvy3mpwkbr7aeuaniuw.streamlit.app/](https://ai-email-spam-detection-eqkhvy3mpwkbr7aeuaniuw.streamlit.app/)

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 99.32% |
| **Precision** | 99.20% |
| **Recall** | 99.30% |
| **F1 Score** | 99.25% |

---

## 🤖 Models Used

- **Naive Bayes**
- **Logistic Regression** (Best Performing)
- **Random Forest**

---

## 🛠️ Technologies

- Python
- Scikit-learn
- NLTK
- Streamlit
- Pandas
- NumPy
- Matplotlib / Seaborn

---

## 📁 Project Structure  

  AI-EMAIL-SPAM-DETECTION/  
│  
├── app.py # Streamlit web application  
├── train_model.py # Training script with 3 models  
├── requirements.txt # Dependencies  
├── README.md # Project documentation    
│  
├── data/  
│ └── spam.csv # Dataset   
│  
├── models/  
│ ├── spam_classifier.pkl # Best model  
│ ├── Naive_Bayes.pkl  
│ ├── Logistic_Regression.pkl  
│ └── Random_Forest.pkl  
│  
├── vectorizer/  
│ └── tfidf_vectorizer.pkl  
│  
└── screenshots/  
├── model_comparison.png  
├── confusion_matrices.png  
└── best_model_results.png  

  
---

## 🎯 How It Works

1. **Enter an email message** in the text box
2. **Click Predict** button
3. The system analyzes the text using NLP
4. Get instant result: **SPAM** or **HAM (Not Spam)**
5. View **Confidence Score** for the prediction

---

## 🚀 Run Locally

### Prerequisites

- Python 3.8+
- pip package manager

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/SoftCr8orsOfficial/AI-EMAIL-SPAM-DETECTION.git
cd AI-EMAIL-SPAM-DETECTION

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# 4. Train the model
python train_model.py

# 5. Run the Streamlit app
streamlit run app.py
py
📊 Dataset
Source: SMS Spam Collection Dataset ( Kaggle)

Records: 5,172 SMS messages

Classes:

Ham: 4,516 (87.4%)

Spam: 653 (12.6%)

📈 Model Comparison
Model              	Accuracy	  Precision	   Recall	    F1 Score    
Naive Bayes         	97.85%	  95.60%	     97.85%    	96.71%    
Logistic Regression 	99.32%	  99.20%	     99.30%   	99.25%  
Random Forest	       98.45%	    98.50%	     98.20%   	98.35%  
🔍 Sample Test Messages  
Spam Messages:  
"FREE MONEY! You have won $1,000,000! Send us your bank details!"  

"Hey sexy! Want to chat? Text me back for some fun! 😊"  
  
"CONGRATULATIONS! You have won a FREE iPhone 15!"  
  
Ham Messages:  
"Hi there! Let's meet for coffee tomorrow at 3pm."  

"Can you please send me the report by 5pm?"  

"Happy Birthday! Wishing you all the best!"  

👥 Contributors  
Usman - Developer  
  
📄 License  
This project is licensed under the MIT License.  
  
📧 Contact  
GitHub: SoftCr8orsOfficial  
  
Email: usman.official.ai@gmail.com  
