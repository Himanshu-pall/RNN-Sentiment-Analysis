import streamlit as st
import torch
import joblib
from model import RNN

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="AI Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# ---------------- Load Vectorizer ----------------
tfidf = joblib.load("tfidf_vectorizer.pkl")

# ---------------- Load Model ----------------
input_size = 5000

model = RNN(input_size)
model.load_state_dict(torch.load("rnn_sentiment_model.pth", map_location=torch.device("cpu")))
model.eval()

# ---------------- Custom CSS ----------------
st.markdown("""
<style>
.main {
    background-color:#0E1117;
}

.stButton>button {
    width:100%;
    background:linear-gradient(90deg,#4CAF50,#2196F3);
    color:white;
    border-radius:12px;
    height:3em;
    font-size:18px;
    font-weight:bold;
}

.stTextArea textarea{
    border-radius:12px;
    font-size:17px;
}

h1{
    text-align:center;
}

.footer{
    text-align:center;
    color:gray;
    font-size:15px;
    margin-top:40px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Title ----------------
st.title("🎬 Movie Review Sentiment Analysis")
st.markdown("### 🤖 AI Powered RNN Sentiment Classifier")
st.write("Enter a movie review below and let the trained RNN model predict whether the sentiment is Positive or Negative.")

review = st.text_area(
    "📝 Enter your movie review",
    height=180,
    placeholder="Example: This movie was absolutely amazing! The acting was brilliant..."
)

if st.button("🔍 Predict Sentiment"):

    if review.strip() == "":
        st.warning("⚠️ Please enter a review.")
    else:

        review_vector = tfidf.transform([review]).toarray()

        review_tensor = torch.tensor(review_vector, dtype=torch.float32)
        review_tensor = review_tensor.unsqueeze(1)

        with torch.no_grad():
            output = model(review_tensor)
            probability = torch.sigmoid(output).item()

        st.divider()

        if probability >= 0.5:
            st.success("😊 Positive Review")
            st.progress(int(probability*100))
            st.metric("Confidence", f"{probability*100:.2f}%")
        else:
            st.error("😞 Negative Review")
            st.progress(int((1-probability)*100))
            st.metric("Confidence", f"{(1-probability)*100:.2f}%")

st.markdown("---")

st.markdown(
    """
<div class='footer'>
🚀 Developed with ❤️ using <b>PyTorch</b>, <b>RNN</b>, <b>TF-IDF</b> & <b>Streamlit</b><br><br>
<b>Made by Himanshu Prashar 😎</b>
</div>
""",
unsafe_allow_html=True
)