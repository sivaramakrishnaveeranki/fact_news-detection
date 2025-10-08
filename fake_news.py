# app.py
import streamlit as st
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch

# -------------------------------
# STEP 0: PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="📰 Fake News Detector",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# STEP 1: CUSTOM CSS STYLING
# -------------------------------
st.markdown("""
<style>
/* BODY */
body {
    background-color: #f0f2f6;
    font-family: 'Segoe UI', sans-serif;
}

/* HEADER */
h1 {
    color: #2c3e50;
    text-align: center;
}

/* TEXT AREA */
.stTextArea>div>textarea {
    font-size: 16px;
    height: 200px;
    border-radius: 12px;
    padding: 15px;
}

/* BUTTON */
.stButton>button {
    background-color: #1f77b4;
    color: white;
    font-size: 18px;
    height: 50px;
    width: 250px;
    border-radius: 12px;
}

/* SUCCESS & ERROR */
.css-1kyxreq {border-radius:12px !important;} /* For messages */
</style>
""", unsafe_allow_html=True)

# -------------------------------
# STEP 2: APP TITLE
# -------------------------------
st.markdown("<h1 style='color:red;'>Fake News Detector</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;font-size:18px;'>Detect if a news article is <b>REAL </b> or <b>FAKE </b> instantly!</p>", unsafe_allow_html=True)
st.markdown("---")

# -------------------------------
# STEP 3: LOAD MODEL & TOKENIZER
# -------------------------------
@st.cache_resource
def load_model():
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased",
        num_labels=1
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return tokenizer, model, device

tokenizer, model, device = load_model()

# -------------------------------
# STEP 4: USER INPUT AREA
# -------------------------------
st.subheader("Paste your news article below:")
user_input = st.text_area("📝 Enter News Here", "")

# -------------------------------
# STEP 5: PREDICTION BUTTON
# -------------------------------
if st.button("Check News"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some news text to analyze.")
    else:
        # Tokenize and predict
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {key: val.to(device) for key, val in inputs.items()}
        model.eval()
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.sigmoid(outputs.logits)[0][0].cpu().item()
        
        # DISPLAY CARD STYLE RESULT
        if probs >= 0.5:
            st.markdown(f"""
                <div style='
                    background-color:#d4edda;
                    padding:20px;
                    border-radius:15px;
                    text-align:center;
                    color:#155724;
                    font-size:22px;
                    font-weight:bold;
                    box-shadow: 5px 5px 15px #aaa;
                '>
                ✅ This news seems REAL 
                <br>
                Probability of being REAL: {probs:.2f}
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
                <div style='
                    background-color:#f8d7da;
                    padding:20px;
                    border-radius:15px;
                    text-align:center;
                    color:#721c24;
                    font-size:22px;
                    font-weight:bold;
                    box-shadow: 5px 5px 15px #aaa;
                '>
                ❌ This news seems FAKE
                <br>
                Probability of being REAL: {probs:.2f}
                </div>
            """, unsafe_allow_html=True)

# -------------------------------
# STEP 6: EXAMPLES AND TIPS
# -------------------------------
st.markdown("---")
st.subheader("💡 Example News Texts for Testing")
st.markdown("""
**Fake News Examples:**  
- "Aliens have been secretly living among humans for decades."  
- "Drinking gold tea daily extends your life to 200 years."  

**Real News Examples:**  
- "NASA’s James Webb Telescope captures stunning galaxy images."  
- "UN Climate Change Conference concludes with emission commitments."
""")

# -------------------------------
# STEP 7: FOOTER
# -------------------------------
st.markdown("<center>Made with your love and support(SRK)</center>", unsafe_allow_html=True)
