import streamlit as st
import joblib
import re
import os
import time
import requests

st.set_page_config(
    page_title="Scientific Paper Classifier",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .main { background: #0f1117; }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6ee7f7, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    .result-card {
        background: linear-gradient(135deg, #1e293b, #0f172a);
        border: 1px solid #334155;
        border-left: 4px solid #6ee7f7;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
    }
    .category-badge {
        display: inline-block;
        background: linear-gradient(135deg, #6ee7f722, #a78bfa22);
        border: 1px solid #6ee7f7;
        border-radius: 20px;
        padding: 0.4rem 1.2rem;
        font-size: 1.1rem;
        font-weight: 700;
        color: #6ee7f7;
        margin-bottom: 1rem;
    }
    .confidence-bar-container {
        background: #1e293b;
        border-radius: 8px;
        height: 10px;
        width: 100%;
        margin: 4px 0 12px 0;
    }
    .confidence-bar {
        background: linear-gradient(90deg, #6ee7f7, #a78bfa);
        border-radius: 8px;
        height: 10px;
    }
    .ai-summary-box {
        background: #1a1f2e;
        border: 1px solid #334155;
        border-left: 4px solid #a78bfa;
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        color: #e2e8f0;
        line-height: 1.7;
    }
    .stat-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .stat-number {
        font-size: 1.8rem;
        font-weight: 700;
        color: #6ee7f7;
    }
    .stat-label {
        color: #94a3b8;
        font-size: 0.85rem;
    }
    .stTextArea textarea {
        background: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.9rem !important;
    }
    .stButton > button {
        background: linear-gradient(135deg, #6ee7f7, #a78bfa) !important;
        color: #0f1117 !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        font-size: 1rem !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        opacity: 0.9 !important;
        transform: translateY(-1px) !important;
    }
    div[data-testid="stSidebar"] {
        background: #0d1117 !important;
        border-right: 1px solid #1e293b !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    try:
        pipeline = joblib.load('models/pipeline.pkl')
        le = joblib.load('models/label_encoder.pkl')
        return pipeline, le
    except FileNotFoundError:
        return None, None


pipeline, le = load_models()


CATEGORY_ICONS = {
    'Computer Science':       '💻',
    'Mathematics':            '📐',
    'Physics':                '⚛️',
    'Astrophysics':           '🔭',
    'Condensed Matter':       '🧲',
    'Quantum Physics':        '🌀',
    'High Energy Physics':    '💥',
    'General Relativity':     '🌌',
    'Electrical Engineering': '⚡',
    'Statistics':             '📊',
    'Quantitative Biology':   '🧬',
    'Economics':              '📈',
    'Nonlinear Sciences':     '🌊',
}

EXAMPLE_ABSTRACTS = {
    "   Machine Learning": (
        "We present a novel transformer-based architecture for multi-task learning that "
        "achieves state-of-the-art results on natural language understanding benchmarks. "
        "Our model uses sparse attention mechanisms to reduce computational complexity "
        "while maintaining high accuracy on downstream tasks including question answering, "
        "text classification, and named entity recognition."
    ),
    "   Astrophysics": (
        "We report the discovery of a new exoplanet candidate using radial velocity measurements "
        "from the HARPS spectrograph. The planet orbits a sun-like G-type star with a period of "
        "142 days and a minimum mass of 2.3 Jupiter masses. Atmospheric modeling suggests "
        "the presence of water vapor absorption features in the infrared spectrum."
    ),
    "   Mathematics": (
        "We prove a new generalization of the Riemann hypothesis for a family of L-functions "
        "associated to automorphic forms. Using techniques from spectral theory and analytic "
        "number theory, we establish zero-free regions for these L-functions and derive "
        "consequences for the distribution of prime numbers in arithmetic progressions."
    ),
    "   Biology": (
        "We investigate the molecular mechanisms underlying CRISPR-Cas9 off-target cleavage "
        "in human stem cells. Using high-throughput sequencing and structural analysis, we "
        "identify key protein-DNA interactions that determine specificity. Our findings suggest "
        "new strategies for improving the precision of gene editing tools for therapeutic applications."
    ),
}


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\$.*?\$', ' math ', text)
    text = re.sub(r'\\[a-z]+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def predict_category(title, abstract):
    combined = clean_text(title) + ' ' + clean_text(abstract)
    label_idx = pipeline.predict([combined])[0]
    proba = None
    if hasattr(pipeline, 'predict_proba'):
        proba = pipeline.predict_proba([combined])[0]
    return le.inverse_transform([label_idx])[0], proba


def get_ai_summary(title: str, abstract: str, predicted_category: str, api_key: str) -> str:
    prompt = f"""You are a science communicator. A paper has been classified as "{predicted_category}".

Title: {title}
Abstract: {abstract}

Please provide:
1. **Plain-language summary** (2-3 sentences, as if explaining to a curious non-expert)
2. **Why it matters** (1-2 sentences on real-world impact)
3. **Key concepts** (3-5 bullet points of terms a reader should know)

Keep the tone engaging and accessible."""

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "llama-3.3-70b-versatile",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500,
            "temperature": 0.7,
        },
        timeout=30,
    )

    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    elif response.status_code == 401:
        raise ValueError("Invalid Groq API key. Check your key at console.groq.com.")
    elif response.status_code == 429:
        raise ValueError("Rate limit hit. Wait a moment and try again.")
    else:
        raise ValueError(f"Groq API error {response.status_code}: {response.text}")


with st.sidebar:
    st.markdown("## ⚙️ Settings")

    groq_key = st.text_input(
        "Groq API Key (for AI summaries)",
        type="password",
        placeholder="gsk_...",
        help="Free at console.groq.com — no credit card needed"
    )
    use_ai = st.toggle("Enable AI Summaries", value=bool(groq_key))

    if not groq_key:
        st.caption("Get a free key at [console.groq.com](https://console.groq.com)")

    st.divider()
    st.markdown("## Quick Examples")
    st.markdown("Click to auto-fill the form:")
    selected_example = None
    for label, text in EXAMPLE_ABSTRACTS.items():
        if st.button(label, use_container_width=True):
            selected_example = (label.split(' ', 1)[1], text)

    st.divider()
    st.markdown("## Model Info")
    if pipeline is not None:
        st.success("Model loaded")
        st.markdown("**Type:** LinearSVC + TF-IDF")
        st.markdown(f"**Classes:** {len(le.classes_)}")
        st.markdown("**Features:** 30,000 TF-IDF terms")
    else:
        st.warning("⚠️ Model not found. Run the notebook first.")

    st.divider()
    st.markdown("## 🔗 Links")
    st.markdown("[GitHub](https://github.com/dseitj/scientific-paper-classifier.git)")
    st.markdown("[Dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv)")


st.markdown('<div class="hero-title">📚 Scientific Paper Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Classify scientific papers by subject area using ML — '
    'powered by TF-IDF + LinearSVC, with AI-generated explanations via Groq (free)</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)
stats = [
    ("1.7M+", "Papers in dataset"),
    ("11",    "Subject categories"),
    ("~87%",  "Model accuracy"),
    ("30K",   "TF-IDF features"),
]
for col, (num, label) in zip([col1, col2, col3, col4], stats):
    with col:
        st.markdown(
            f'<div class="stat-card"><div class="stat-number">{num}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True
        )

st.markdown("---")
st.markdown("### Classify a Paper")


if 'title' not in st.session_state:
    st.session_state.title = ''
if 'abstract' not in st.session_state:
    st.session_state.abstract = ''

if selected_example:
    st.session_state.title    = selected_example[0]
    st.session_state.abstract = selected_example[1]

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    title_input = st.text_input(
        "Paper Title",
        value=st.session_state.title,
        placeholder="Enter the paper title...",
        key="title_input"
    )
    abstract_input = st.text_area(
        "Abstract",
        value=st.session_state.abstract,
        placeholder="Paste the paper abstract here...",
        height=220,
        key="abstract_input"
    )
    classify_btn = st.button("Classify Paper", use_container_width=True)

with col_right:
    if classify_btn:
        if not abstract_input.strip():
            st.warning("Please enter an abstract.")
        elif pipeline is None:
            st.error("Model not loaded. Please run the notebook first.")
        else:
            with st.spinner("Classifying..."):
                time.sleep(0.3)
                predicted, proba = predict_category(title_input, abstract_input)
                icon = CATEGORY_ICONS.get(predicted, '🔬')

            st.markdown(
                f'<div class="result-card">'
                f'<div style="color:#94a3b8; font-size:0.85rem; margin-bottom:6px;">PREDICTED CATEGORY</div>'
                f'<div class="category-badge">{icon} {predicted}</div>',
                unsafe_allow_html=True
            )

            if proba is not None:
                st.markdown("**Confidence by category:**")
                sorted_idx = proba.argsort()[::-1][:6]
                for idx in sorted_idx:
                    cat       = le.classes_[idx]
                    prob      = proba[idx]
                    cat_icon  = CATEGORY_ICONS.get(cat, '🔬')
                    bar_width = int(prob * 100)
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">'
                        f'  <span style="width:180px;font-size:0.82rem;color:#e2e8f0">{cat_icon} {cat}</span>'
                        f'  <div class="confidence-bar-container" style="flex:1">'
                        f'    <div class="confidence-bar" style="width:{bar_width}%"></div>'
                        f'  </div>'
                        f'  <span style="width:45px;text-align:right;font-size:0.82rem;color:#6ee7f7">{prob:.1%}</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
            st.markdown('</div>', unsafe_allow_html=True)

            if use_ai and groq_key:
                st.markdown("**AI-Powered Summary:**")
                with st.spinner("Generating AI summary..."):
                    try:
                        summary = get_ai_summary(
                            title_input or "Untitled",
                            abstract_input,
                            predicted,
                            groq_key,
                        )
                        st.markdown(
                            f'<div class="ai-summary-box">{summary}</div>',
                            unsafe_allow_html=True
                        )
                    except Exception as e:
                        st.error(f"AI summary failed: {e}")
            elif use_ai and not groq_key:
                st.info("Add your free Groq API key in the sidebar to enable AI summaries.")
    else:
        st.markdown(
            '<div style="background:#1e293b;border:1px dashed #334155;border-radius:12px;'
            'padding:3rem;text-align:center;color:#475569;">'
            '<div style="font-size:3rem">🔬</div>'
            '<div style="font-size:1.1rem;margin-top:1rem">Enter a title and abstract,<br>then click Classify</div>'
            '</div>',
            unsafe_allow_html=True
        )

st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#475569;font-size:0.85rem;">'
    'Built for Data Science & AI Final Project · '
    'Dataset: <a href="https://www.kaggle.com/datasets/Cornell-University/arxiv" '
    'style="color:#6ee7f7">arXiv on Kaggle</a> · '
    'Model: TF-IDF + LinearSVC · AI: Groq (free, llama-3.3-70b-versatile)'
    '</div>',
    unsafe_allow_html=True
)