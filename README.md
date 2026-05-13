# 📚 arXiv Paper Category Classifier

> A hybrid ML + AI system that classifies scientific papers by subject area using TF-IDF + LinearSVC, with AI-generated explanations powered by Groq (free).

![Main Page](screenshots/main.png)

---

## 🎯 Overview

This project automatically classifies scientific papers from the [arXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) into subject categories (Computer Science, Astrophysics, Mathematics, etc.) based on their title and abstract.

**Approach: Hybrid (ML + AI)**
- **ML**: TF-IDF vectorization → Logistic Regression (baseline) → LinearSVC (improved)
- **AI**: Groq LLM (llama-3.3-70b-versatile) generates plain-language paper summaries
- **App**: Interactive Streamlit web interface

---

## 📊 Results

| Model | Accuracy | F1 Macro |
|-------|----------|----------|
| Logistic Regression *(baseline)* | ~87% | ~0.76 |
| **LinearSVC *(improved)*** | **~87%** | **~0.76** |

The models perform nearly identically — confirming that TF-IDF text classification is inherently a linear problem. The key difference is that **weighted F1 = 0.87**, showing strong performance on high-volume categories. Rare categories (Statistics, Nonlinear Sciences) score lower simply due to limited training data.

---

## 🖥️ App Screenshots

### Classification Result
![Classification](screenshots/result.png)

### AI-Powered Summary
![AI Summary](screenshots/summary.png)

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/arxiv-classifier.git
cd arxiv-classifier
pip install -r requirements.txt
```

### 2. Add your model files

Place the trained model files in the `models/` folder:
```
models/
├── pipeline.pkl
└── label_encoder.pkl
```

Train them yourself by running the notebook — see [Notebook](#-notebook) section below.

### 3. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### 4. (Optional) Enable AI summaries

Get a free Groq API key at [console.groq.com](https://console.groq.com) — no credit card needed. Paste it in the sidebar.

---

## 🗂️ Project Structure

```
arxiv-classifier/
│
├── app.py                  # Streamlit web app
├── requirements.txt        # Python dependencies
├── README.md
│
├── models/
│   ├── pipeline.pkl        # trained TF-IDF + LinearSVC pipeline
│   └── label_encoder.pkl   # label encoder for categories
│
├── notebooks/
│   └── analysis.ipynb      # full EDA + model training
│
└── screenshots/            # app screenshots
```

---

## 📓 Notebook

The notebook (`notebooks/analysis.ipynb`) covers:

| Section | Description |
|---------|-------------|
| 1. Load Data | Downloads arXiv dataset via Kaggle API, loads 200K papers |
| 2. EDA | Category distribution, publication trends, abstract length analysis |
| 3. Preprocessing | Text cleaning, label encoding, train/test split |
| 4. TF-IDF | 30K features, bigrams, sublinear TF normalization |
| 5. Baseline | Logistic Regression + evaluation metrics |
| 6. Improved | LinearSVC + evaluation metrics |
| 7. Comparison | Side-by-side metrics table + bar chart |
| 8. Save | Pipeline + label encoder saved with joblib |
| 9. Feature Importance | Top discriminative terms per category |
| 10. Conclusions | Findings + potential improvements |

---

## 🧠 Technical Details

### Text Preprocessing
- Lowercase normalization
- LaTeX math replacement (`$...$` → `math`)
- LaTeX command removal
- Non-alphabetic character stripping

### TF-IDF Configuration
- `max_features = 30,000`
- `ngram_range = (1, 2)` — unigrams + bigrams
- `sublinear_tf = True` — log normalization
- `min_df = 3` — ignore very rare terms

### Why LinearSVC over XGBoost?
TF-IDF produces high-dimensional sparse features where each term is already a strong linear signal. LinearSVC is specifically designed for this — it finds optimal hyperplanes in sparse space efficiently. XGBoost is built for dense tabular data with feature interactions, making it slower and less accurate here.

### Why LinearSVC ≈ Logistic Regression?
Both are linear classifiers operating on the same TF-IDF features. This confirms that bag-of-words classification is a linear problem — domain vocabulary alone is sufficient to separate categories.

---

## 🤖 AI Component

The app uses **Groq's LLM API** (llama-3.3-70b-versatile) to generate:
1. Plain-language summary (2-3 sentences for non-experts)
2. Real-world impact (why the research matters)
3. Key concepts (3-5 terms to know)

Groq was chosen over OpenAI for its **free tier** and **faster inference speed**.

---

## 📁 Dataset

- **Source:** [arXiv Dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) by Cornell University
- **Size:** 1.7M+ papers, ~4GB JSON
- **Fields used:** `title`, `abstract`, `categories`, `update_date`
- **Sample used:** 200,000 papers

---

## 📈 Potential Improvements

- Use **SciBERT** embeddings instead of TF-IDF for semantic understanding
- Fine-tune a pre-trained model on arXiv categories
- Deploy to Streamlit Cloud for public access
- Collect more data for rare categories (Statistics, Nonlinear Sciences)
- Multi-label classification — papers often belong to multiple categories

---

## 🌐 Deployment

Live demo: [your-app.streamlit.app](#)

Deployed on [Streamlit Cloud](https://streamlit.io/cloud) — free hosting directly from GitHub.

---

## 📄 License

MIT License — free to use and modify.

---

*Final project for Data Science & AI Course*
