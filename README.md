# Paper Category Classifier

> A hybrid ML + AI system that classifies scientific papers by subject area using TF-IDF + LinearSVC, with AI-generated explanations powered by Groq (free).

---

## Overview

This project automatically classifies scientific papers from the [arXiv dataset](https://www.kaggle.com/datasets/Cornell-University/arxiv) into subject categories (Computer Science, Astrophysics, Mathematics, etc.) based on their title and abstract.

**Approach: Hybrid (ML + AI)**
- **ML**: TF-IDF vectorization → Logistic Regression (baseline) → LinearSVC (improved)
- **AI**: Groq LLM (llama-3.3-70b-versatile) generates plain-language paper summaries
- **App**: Interactive Streamlit web interface

---

## Results

| Model | Accuracy | F1 Macro |
|-------|----------|----------|
| Logistic Regression *(baseline)* | 86.78% | 0.7381 |
| **LinearSVC *(improved)*** | **87.37%** | **0.7585** |

LinearSVC outperforms the baseline on both metrics. The macro F1 of 0.76 is pulled down by rare categories — Statistics (298 test samples) and Nonlinear Sciences (473) — which simply lack enough training data. The weighted F1 of 0.87 better reflects real-world performance, as it accounts for category frequency. Categories with rich vocabularies like Astrophysics (0.95) and Mathematics (0.92) score highest.

### Model Comparison
![Model Comparison](screenshots/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](screenshots/cm_linearsvc.png)

---

## App Screenshots

### Classification Result
![Classification](screenshots/result.png)

### AI-Powered Summary
![AI Summary](screenshots/summary.png)

---

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/dseitj/scientific-paper-classifier.git
cd scientific-paper-classifier
pip install -r requirements.txt
```

### 2. Add your model files

Place the trained model files in the `models/` folder:
```
models/
├── pipeline.pkl
└── label_encoder.pkl
```

Train them yourself by running the notebook — see the [Notebook](#notebook) section below.

### 3. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

### 4. (Optional) Enable AI summaries

Get a free Groq API key at [console.groq.com](https://console.groq.com) — no credit card needed. Paste it in the sidebar.

---

## Notebook

The notebook (`analysis.ipynb`) covers:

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

## Technical Details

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

### Why LinearSVC over Logistic Regression?
Both are linear classifiers, but LinearSVC optimizes a different objective — it maximizes the margin between classes rather than minimizing log-loss. On high-dimensional sparse text data this gives LinearSVC a small but consistent edge, especially for categories that sit close to decision boundaries. It is also significantly faster to train at scale, making it the standard choice for text classification in production.

---

## AI Component

The app uses **Groq's LLM API** (llama-3.3-70b-versatile) to generate:
1. Plain-language summary (2-3 sentences for non-experts)
2. Real-world impact (why the research matters)
3. Key concepts (3-5 terms to know)

Groq was chosen over OpenAI for its **free tier** and **faster inference speed**.

---

## Dataset

- **Source:** [arXiv Dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv) by Cornell University
- **Size:** 1.7M+ papers, ~4GB JSON
- **Fields used:** `title`, `abstract`, `categories`, `update_date`
- **Sample used:** 200,000 papers

---

## Potential Improvements

- Use **SciBERT** embeddings instead of TF-IDF for semantic understanding
- Fine-tune a pre-trained model on arXiv categories
- Collect more data for rare categories (Statistics, Nonlinear Sciences)
- Multi-label classification — papers often belong to multiple categories

---

## Deployment

Live demo: [scientific-paper-classifier.streamlit.app](https://scientific-paper-classifier-heykx3wapeediuun3zidtd.streamlit.app/)

Deployed on [Streamlit Cloud](https://streamlit.io/cloud) — free hosting directly from GitHub.

---

## License

MIT License — © DANIYA SEITZHAPAROVA

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the software, and to permit persons to whom the software is furnished to do so.

---

*Final project for AlphaEdu Data Science & AI Course*