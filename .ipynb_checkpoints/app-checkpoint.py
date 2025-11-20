import gradio as gr
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    stop_words = set(stopwords.words('english'))
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

def predict_spam(message):
    cleaned = clean_text(message)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    label = "🚫 Spam" if prediction == 0 else "✅ Ham (Not Spam)"
    return label

demo = gr.Interface(
    fn=predict_spam,
    inputs=gr.Textbox(lines=5, placeholder="Enter your email or SMS here..."),
    outputs="text",
    title="📧 Spam Email / SMS Detector",
    description="Detects whether a message is spam or not using an AI model."
)

demo.launch(share=True)