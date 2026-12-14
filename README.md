# 📄 AI-Powered Smart Resume Analyser & Career Recommendation System

A fully **offline**, beginner-friendly web application that analyses PDF resumes using real NLP and machine-learning techniques.  
No API keys. No paid services. Everything runs locally in your browser via Streamlit.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)
![spaCy](https://img.shields.io/badge/spaCy-3.7%2B-09a3d5?logo=spacy)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🖼️ What It Does

Upload a PDF resume, optionally paste a job description, and instantly get:

- An **explainable resume score** out of 100
- **60+ technical skills** detected via NLP
- **Career recommendations** ranked by how well your skills match each role
- A **skill gap report** showing exactly what to learn for each career path
- A **job description match score** using TF-IDF cosine similarity
- A list of **missing keywords** to improve ATS screening pass rates
- An **interactive dashboard** with gauge charts, radar chart, and bar charts

---

## ✨ Features

| Feature | Detail |
|---|---|
| PDF text extraction | Reads any text-based PDF using PyMuPDF |
| Skill detection | Matches 60+ skills across programming, ML, cloud, databases, and DevOps |
| Resume scoring | Four-component weighted score — fully explainable |
| Career recommendations | Ranks 6 career paths by skill-profile coverage |
| Skill gap analysis | Per-career breakdown of skills you have vs. skills you need |
| Job description matching | TF-IDF cosine similarity with bigram support |
| Missing keyword report | Top-20 high-weight JD terms not found in your resume |
| Interactive dashboard | Plotly gauge, radar, and horizontal bar charts |

### Career paths covered
- Python Developer
- Java Developer
- Data Analyst
- Web Developer
- Machine Learning Engineer
- NLP Engineer

---

## 🗂️ Project Structure

```
resume_analyzer/
├── app.py            # Main Streamlit application — all logic and UI in one file
├── requirements.txt  # Python dependencies
├── README.md         # Project documentation
└── .gitignore        # Excludes venv, __pycache__, .DS_Store, and temp files
```

---

## 🛠️ Tech Stack

| Library | Version used | Purpose |
|---|---|---|
| [Streamlit](https://streamlit.io) | 1.68 | Web UI framework |
| [spaCy](https://spacy.io) | 3.8 | NLP — model loading, text processing, skill extraction |
| [scikit-learn](https://scikit-learn.org) | 1.9 | TF-IDF vectoriser and cosine similarity |
| [PyMuPDF](https://pymupdf.readthedocs.io) | 1.24.14 | PDF text extraction (pinned — newer versions require building from source) |
| [Pandas](https://pandas.pydata.org) | 3.1 | Tabular data for the career match table |
| [Plotly](https://plotly.com/python) | 7.2 | Interactive charts |
| [Matplotlib](https://matplotlib.org) | 3.11 | Required by Pandas Styler `background_gradient` |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or later
- `pip` package manager

### 1 · Clone the repository

```bash
git clone https://github.com/<your-username>/resume_analyzer.git
cd resume_analyzer
```

### 2 · Create and activate a virtual environment

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3 · Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4 · Download the spaCy language model

```bash
python -m spacy download en_core_web_md
```

> **Fallback:** If the medium model fails to download, the app automatically falls back to the small model:
> ```bash
> python -m spacy download en_core_web_sm
> ```

### 5 · Run the application

```bash
streamlit run app.py
```

Open **https://resumeanalyzer-ucp33uhrxgkmhsszcquudr.streamlit.app/** in your browser.

---

## 🧠 How Resume Scoring Works

The score is calculated out of 100 across four components:

| Component | Max points | What it measures |
|---|---|---|
| Skills breadth | 35 | Number of distinct technical skills detected (20+ = full marks) |
| Career match | 40 | Coverage of the best-matching career profile's required skills |
| Content length | 15 | Word count — 300–2000 words scores full marks |
| Section coverage | 10 | Presence of standard sections: Summary, Skills, Experience, Education, Projects |

**Score bands**

| Score | Rating |
|---|---|
| 70–100 | Strong ✅ |
| 40–69 | Average ⚠️ |
| 0–39 | Needs work ❌ |

---

## 📝 How Job Description Matching Works

1. Your resume text and the pasted JD are both vectorised with **TF-IDF** (Term Frequency–Inverse Document Frequency), including bigrams (two-word phrases like "machine learning").
2. **Cosine similarity** measures vocabulary alignment between the two documents.
3. Terms with high JD weight that are absent from your resume become the **missing keyword** list.

| Similarity | Interpretation |
|---|---|
| ≥ 70 % | Strong match — well aligned with this role |
| 40–69 % | Moderate match — consider tailoring your resume |
| < 40 % | Weak match — significant keyword gaps exist |

---

## ⚠️ Limitations

- **Scanned / image PDFs** — PyMuPDF extracts text from text-based PDFs only. Scanned resumes need OCR (e.g. `pytesseract`), which is not included.
- **Skill vocabulary** — The built-in list covers 60+ common technical skills. Niche or domain-specific tools may not be detected; edit `SKILL_PATTERNS` in `app.py` to add your own.
- **JD similarity method** — TF-IDF is keyword-based. Semantic approaches (e.g. sentence-BERT embeddings) would be more accurate but are significantly heavier to run locally.

---

## 🤝 Contributing

1. Fork the repo and create a feature branch (`git checkout -b feature/my-feature`).
2. Commit your changes (`git commit -m "Add my feature"`).
3. Push to the branch (`git push origin feature/my-feature`).
4. Open a Pull Request.

---

## 📄 Licence

Distributed under the **MIT Licence**. See [`LICENSE`](LICENSE) for details.
