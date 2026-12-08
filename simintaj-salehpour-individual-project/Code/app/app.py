"""FinBuddy: homepage and application navigation."""
import importlib
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="FinBuddy", page_icon="🛡️", layout="wide")

BASE_DIR = Path(__file__).resolve().parents[1]
METRICS_PATH = BASE_DIR / "results/message/metrics/test/all_models_comparison.csv"

PAGES = {
    "Home": None,
    "SMS Detection": "sms_page",
    "Email Detection": "email_page",
    "Explainable AI": "explainability_page",
    "FinBuddyChat": "assistant_page",
    "About Project": None,
}

st.markdown("""
<style>
[data-testid="stSidebar"] {background-color: #10243b; color: #ffffff;}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {color: #ffffff;}
.finbuddy-hero {background: #10243b; color: white; padding: 2rem;
 border-radius: 14px; margin-bottom: 1.5rem;}
.finbuddy-hero h1 {color: #5eead4; margin: 0;}
.finbuddy-hero p {color: #e2e8f0; margin-bottom: 0;}
</style>
""", unsafe_allow_html=True)


def home():
    st.markdown("""
    <div class="finbuddy-hero">
      <h1>Stay safe. Stay informed.</h1>
      <p>AI-powered SMS and email fraud detection, explainable predictions,
      and practical fraud prevention guidance.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Explore FinBuddy")
    features = [
        ("SMS Detection", "Analyze messages with four trained NLP models."),
        ("Email Detection", "Identify potentially suspicious emails."),
        ("Explainable AI", "Explore the features behind predictions using LIME and SHAP."),
        ("FinBuddyChat", "Get fraud prevention guidance through our RAG assistant."),
    ]
    for start in range(0, len(features), 2):
        for col, (name, description) in zip(st.columns(2), features[start:start+2]):
            with col:
                with st.container(border=True):
                    st.subheader(name)
                    st.write(description)
                    st.button("Open " + name, key="open_" + name,
                              on_click=navigate, args=(name,))

    st.divider()
    st.caption("Research prototype. Predictions are not guarantees of safety.")


def navigate(page):
    st.session_state["page"] = page



def about():
    st.markdown("""
    <div class="finbuddy-hero">
        <h1>About FinBuddy</h1>
        <p>Intelligent fraud detection, explainable AI,
        and evidence-based fraud prevention guidance.</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "George Washington University | DATS 6312 – Natural Language Processing "
        "| Fall 2026 | Group 6"
    )

    st.subheader("Project Overview")

    st.write(
        "FinBuddy is a graduate Natural Language Processing project "
        "designed to help users identify potentially fraudulent SMS "
        "messages and emails, understand model predictions, and access "
        "practical fraud prevention guidance."
    )

    st.write(
        "The project combines traditional machine learning, deep learning, "
        "transformer-based models, explainable AI, and retrieval-augmented "
        "generation in a unified interactive application."
    )

    st.divider()
    st.subheader("Core Components")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.subheader("📱 SMS Detection")

            st.write(
                "Classifies SMS messages into four categories: "
                "Ham, Spam, Phishing, and Scam."
            )

            st.markdown("""
            **Classification models:**
            - TF-IDF + Logistic Regression
            - BiLSTM + Attention
            - BiLSTM + GloVe + Attention
            - BERT
            """)

        with st.container(border=True):
            st.subheader("🔍 Explainable AI")

            st.write(
                "Explains individual model predictions and compares "
                "the behavior of two explanation methods."
            )

            st.markdown("""
            - LIME word-level explanations
            - SHAP token-level contributions
            - Live SMS and email explanations
            - Experimental comparison results
            - Feature agreement and execution time
            """)

    with col2:
        with st.container(border=True):
            st.subheader("📧 Email Detection")

            st.write(
                "Classifies emails into four categories: "
                "Ham, Spam, Phishing, and Financial Scam."
            )

            st.markdown("""
            **Model families:**
            - TF-IDF + Logistic Regression
            - BiLSTM
            - GloVe-based neural networks
            - DistilBERT
            - Noise-augmented model variants
            """)

        with st.container(border=True):
            st.subheader("💬 FinBuddyChat")

            st.write(
                "A Retrieval-Augmented Generation (RAG) assistant "
                "designed to provide practical fraud prevention guidance."
            )

            st.markdown("""
            - Fraud awareness
            - Suspicious message guidance
            - Recommended safety actions
            - Knowledge retrieval
            - Grounded response generation
            """)

    st.divider()
    st.subheader("Research Methodology")

    st.markdown("""
    The project investigates several important aspects of
    NLP-based fraud detection:

    - Data preprocessing and dataset integration
    - Traditional and deep learning model comparison
    - Performance evaluation using Accuracy, Macro-F1, and Weighted F1
    - Class-level performance and error analysis
    - Robustness testing under text perturbations
    - Noise-based data augmentation
    - LIME and SHAP explainability analysis
    - Retrieval-Augmented Generation for fraud prevention
    """)

    st.divider()
    st.subheader("Technologies")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        **Machine Learning**
        - Scikit-learn
        - TF-IDF
        - Logistic Regression
        """)

    with tech2:
        st.markdown("""
        **Deep Learning & NLP**
        - PyTorch
        - Hugging Face Transformers
        - BERT and DistilBERT
        - GloVe
        """)

    with tech3:
        st.markdown("""
        **Application & Infrastructure**
        - Streamlit
        - LIME and SHAP
        - AWS EC2
        - Python
        """)

    st.divider()
    st.subheader("Limitations and Responsible Use")

    st.markdown("""
    - Model predictions may contain false positives and false negatives.
    - Model confidence is not a calibrated probability of real-world fraud.
    - Performance may vary across datasets and unseen fraud patterns.
    - LIME and SHAP explanations describe model behavior rather than
      independently verifying fraud.
    - Experimental explainability results are based on selected test samples.
    - RAG-generated guidance may be incomplete or inaccurate.
    """)

    st.info(
        "FinBuddy is an educational research prototype developed "
        "at George Washington University. It is not a substitute "
        "for professional financial or cybersecurity advice."
    )


def show_page(page):
    if page == "Home":
        home()
    elif page == "About Project":
        about()
    else:
        module_name = PAGES[page]
        if not Path(__file__).with_name(module_name + ".py").is_file():
            st.title(page)
            st.info("This section is currently under development.")
            return
        module = importlib.import_module(module_name)
        render = getattr(module, "render", None)
        if callable(render):
            render()
        else:
            st.title(page)
            st.info("This section is currently under development.")


with st.sidebar:
    st.title("🛡️ FinBuddy")
    st.caption("AI-powered fraud detection")
    st.radio("Navigation", list(PAGES), key="page")
    st.divider()
    st.caption("George Washington University · NLP Final Project · 2026")

show_page(st.session_state["page"])
st.divider()
st.caption("FinBuddy | Educational research prototype")
