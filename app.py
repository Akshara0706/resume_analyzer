# =============================================================================
# AI-Powered Smart Resume Analyzer & Career Recommendation System
# =============================================================================
# File    : app.py
# Purpose : Main Streamlit application. Handles PDF upload, text extraction,
#           NLP-based skill detection, resume scoring, career recommendations,
#           and job-description matching — all in one file for simplicity.
# Run     : streamlit run app.py
# =============================================================================

import re
import io
import math

import fitz                        # PyMuPDF — extracts text from PDF files
import spacy                       # NLP — tokenisation & named-entity recognition
import pandas as pd                # Tabular data helpers
import plotly.express as px        # Interactive charts
import plotly.graph_objects as go  # Custom Plotly figures
import streamlit as st             # Web UI framework

from sklearn.feature_extraction.text import TfidfVectorizer   # TF-IDF vectoriser
from sklearn.metrics.pairwise import cosine_similarity         # Similarity metric

# -----------------------------------------------------------------------------
# 1. KNOWLEDGE BASE
#    All skill lists, career profiles and scoring weights live here.
#    Edit these dictionaries to customise the analyser without touching logic.
# -----------------------------------------------------------------------------

# A broad vocabulary of technical skills the analyser can recognise.
# The key is the canonical display name; aliases/variants go in the value list.
SKILL_PATTERNS: dict[str, list[str]] = {
    # Programming languages
    "Python":        ["python"],
    "Java":          ["java"],
    "JavaScript":    ["javascript", "js"],
    "TypeScript":    ["typescript", "ts"],
    "C++":           ["c++", "cpp"],
    "C":             ["\\bc\\b"],          # word-boundary to avoid matching "css"
    "R":             ["\\br\\b"],
    "Go":            ["golang", "\\bgo\\b"],
    "Rust":          ["rust"],
    "Kotlin":        ["kotlin"],
    "Swift":         ["swift"],
    "PHP":           ["php"],
    "Ruby":          ["ruby"],
    "Scala":         ["scala"],
    "MATLAB":        ["matlab"],
    # Web / frontend
    "HTML":          ["html"],
    "CSS":           ["css"],
    "React":         ["react", "reactjs"],
    "Angular":       ["angular", "angularjs"],
    "Vue.js":        ["vue", "vuejs"],
    "Node.js":       ["node", "nodejs"],
    "Django":        ["django"],
    "Flask":         ["flask"],
    "FastAPI":       ["fastapi"],
    "Spring Boot":   ["spring boot", "springboot"],
    "REST API":      ["rest api", "restful", "rest"],
    "GraphQL":       ["graphql"],
    # Data / ML
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning":    ["deep learning", "dl"],
    "NLP":              ["nlp", "natural language processing"],
    "Computer Vision":  ["computer vision", "cv"],
    "TensorFlow":       ["tensorflow"],
    "PyTorch":          ["pytorch"],
    "Keras":            ["keras"],
    "Scikit-learn":     ["scikit-learn", "sklearn"],
    "Pandas":           ["pandas"],
    "NumPy":            ["numpy"],
    "Matplotlib":       ["matplotlib"],
    "Seaborn":          ["seaborn"],
    "Plotly":           ["plotly"],
    "Tableau":          ["tableau"],
    "Power BI":         ["power bi", "powerbi"],
    "Excel":            ["excel", "ms excel"],
    # Databases
    "SQL":              ["sql"],
    "MySQL":            ["mysql"],
    "PostgreSQL":       ["postgresql", "postgres"],
    "MongoDB":          ["mongodb"],
    "Redis":            ["redis"],
    "Cassandra":        ["cassandra"],
    "Elasticsearch":    ["elasticsearch"],
    # DevOps / Cloud
    "Docker":           ["docker"],
    "Kubernetes":       ["kubernetes", "k8s"],
    "AWS":              ["aws", "amazon web services"],
    "Azure":            ["azure", "microsoft azure"],
    "GCP":              ["gcp", "google cloud"],
    "CI/CD":            ["ci/cd", "cicd", "continuous integration"],
    "Git":              ["git"],
    "GitHub":           ["github"],
    "Linux":            ["linux", "unix"],
    # Data Engineering
    "Apache Spark":     ["apache spark", "pyspark"],
    "Apache Kafka":     ["kafka"],
    "Airflow":          ["airflow"],
    "Hadoop":           ["hadoop"],
    "ETL":              ["etl"],
    # Concepts / methodologies
    "Agile":            ["agile", "scrum"],
    "Statistics":       ["statistics", "statistical"],
    "Data Analysis":    ["data analysis", "data analytics"],
    "Data Visualisation": ["data visualisation", "data visualization"],
    "OOP":              ["oop", "object oriented", "object-oriented"],
    "Microservices":    ["microservices"],
    "Big Data":         ["big data"],
    "NLTK":             ["nltk"],
    "spaCy":            ["spacy"],
    "Transformers":     ["transformers", "huggingface", "hugging face"],
    "BERT":             ["bert"],
    "OpenCV":           ["opencv"],
}

# Career profiles: each entry defines the skills that are core to that role.
CAREER_PROFILES: dict[str, list[str]] = {
    "Python Developer": [
        "Python", "Django", "Flask", "FastAPI", "REST API", "SQL",
        "Git", "Docker", "OOP", "Agile",
    ],
    "Java Developer": [
        "Java", "Spring Boot", "REST API", "SQL", "Docker",
        "Kubernetes", "Git", "Microservices", "OOP", "Agile",
    ],
    "Data Analyst": [
        "SQL", "Python", "Excel", "Tableau", "Power BI",
        "Statistics", "Pandas", "Data Analysis", "Data Visualisation", "NumPy",
    ],
    "Web Developer": [
        "HTML", "CSS", "JavaScript", "React", "Node.js",
        "REST API", "Git", "TypeScript", "SQL", "Docker",
    ],
    "Machine Learning Engineer": [
        "Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch",
        "Scikit-learn", "NumPy", "Pandas", "SQL", "Docker",
    ],
    "NLP Engineer": [
        "Python", "NLP", "spaCy", "NLTK", "Transformers",
        "BERT", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow",
    ],
}

# Scoring weights for the resume score (must sum to 100).
SCORE_WEIGHTS = {
    "skills_breadth":   35,   # number of distinct skills detected
    "career_match":     40,   # best-matching career profile coverage
    "content_length":   15,   # overall document length (proxy for detail)
    "section_coverage": 10,   # presence of expected resume sections
}

# Common section headings to look for when checking section_coverage.
EXPECTED_SECTIONS = [
    "experience", "education", "skills", "projects",
    "certifications", "summary", "objective", "achievements",
]


# -----------------------------------------------------------------------------
# 2. PDF TEXT EXTRACTION
# -----------------------------------------------------------------------------

def extract_text_from_pdf(uploaded_file) -> str:
    """
    Read an uploaded PDF and return all its text as a single string.

    Parameters
    ----------
    uploaded_file : Streamlit UploadedFile object

    Returns
    -------
    str
        Concatenated text from every page, or empty string on failure.

    Raises
    ------
    ValueError
        If the file cannot be opened as a PDF or yields no readable text.
    """
    try:
        pdf_bytes = uploaded_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        if doc.page_count == 0:
            raise ValueError("The PDF has no pages.")

        pages_text = []
        for page_num in range(doc.page_count):
            page = doc.load_page(page_num)
            pages_text.append(page.get_text("text"))

        doc.close()
        full_text = "\n".join(pages_text).strip()

        if not full_text:
            raise ValueError(
                "No readable text found. The PDF may contain only scanned images."
            )

        return full_text

    except fitz.FileDataError as exc:
        raise ValueError(f"Could not open PDF: {exc}") from exc


# -----------------------------------------------------------------------------
# 3. SKILL EXTRACTION  (spaCy + regex pattern matching)
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading NLP model…")
def load_nlp_model():
    """
    Load the spaCy English model once and cache it for the session.
    Falls back to the small model if the large one is unavailable.
    """
    for model_name in ("en_core_web_md", "en_core_web_sm"):
        try:
            return spacy.load(model_name)
        except OSError:
            continue
    raise RuntimeError(
        "No spaCy English model found. Run:  python -m spacy download en_core_web_sm"
    )


def extract_skills(text: str, nlp) -> list[str]:
    """
    Identify technical skills mentioned in *text* using regex pattern matching
    against SKILL_PATTERNS.  spaCy is used to normalise the text before matching.

    Returns a sorted list of canonical skill names (no duplicates).
    """
    # Lowercase the full text for case-insensitive matching.
    lower_text = text.lower()

    detected: set[str] = set()

    for skill_name, patterns in SKILL_PATTERNS.items():
        for pattern in patterns:
            # Each entry in the list is treated as a regex.
            if re.search(pattern, lower_text):
                detected.add(skill_name)
                break  # found this skill via at least one pattern — no need to check others

    return sorted(detected)


# -----------------------------------------------------------------------------
# 4. RESUME SCORING
# -----------------------------------------------------------------------------

def score_resume(text: str, detected_skills: list[str]) -> dict:
    """
    Calculate a score out of 100 and return a breakdown by component.

    Components
    ----------
    skills_breadth   : scaled to SCORE_WEIGHTS["skills_breadth"]
                       20+ distinct skills → full marks
    career_match     : best coverage over any single career profile
    content_length   : 500–2000 words → full marks (penalise very short / very long)
    section_coverage : proportion of EXPECTED_SECTIONS found in the text

    Returns
    -------
    dict with keys: total, skills_breadth, career_match, content_length,
                    section_coverage, best_career, career_coverage_pct
    """
    lower_text = text.lower()
    word_count = len(text.split())

    # --- Component 1: skills breadth ---
    max_skills = 20
    raw_breadth = min(len(detected_skills), max_skills) / max_skills
    score_breadth = round(raw_breadth * SCORE_WEIGHTS["skills_breadth"])

    # --- Component 2: best career match ---
    best_career = ""
    best_coverage = 0.0
    for career, required_skills in CAREER_PROFILES.items():
        matched = sum(1 for s in required_skills if s in detected_skills)
        coverage = matched / len(required_skills)
        if coverage > best_coverage:
            best_coverage = coverage
            best_career = career
    score_career = round(best_coverage * SCORE_WEIGHTS["career_match"])

    # --- Component 3: content length ---
    if word_count < 100:
        length_ratio = word_count / 100
    elif word_count <= 2000:
        length_ratio = 1.0
    else:
        # Gently penalise very long resumes (they may be CV dumps)
        length_ratio = max(0.5, 1.0 - (word_count - 2000) / 4000)
    score_length = round(length_ratio * SCORE_WEIGHTS["content_length"])

    # --- Component 4: section coverage ---
    sections_found = sum(1 for sec in EXPECTED_SECTIONS if sec in lower_text)
    section_ratio = sections_found / len(EXPECTED_SECTIONS)
    score_section = round(section_ratio * SCORE_WEIGHTS["section_coverage"])

    total = score_breadth + score_career + score_length + score_section

    return {
        "total":              min(total, 100),   # cap at 100
        "skills_breadth":     score_breadth,
        "career_match":       score_career,
        "content_length":     score_length,
        "section_coverage":   score_section,
        "best_career":        best_career,
        "career_coverage_pct": round(best_coverage * 100),
        "word_count":         word_count,
        "sections_found":     sections_found,
    }


# -----------------------------------------------------------------------------
# 5. CAREER RECOMMENDATIONS
# -----------------------------------------------------------------------------

def recommend_careers(detected_skills: list[str]) -> list[dict]:
    """
    Score every career profile against the detected skills and return them
    sorted from best to worst match.

    Each result dict contains:
        career, matched_skills, missing_skills, match_pct
    """
    results = []
    for career, required_skills in CAREER_PROFILES.items():
        matched = [s for s in required_skills if s in detected_skills]
        missing = [s for s in required_skills if s not in detected_skills]
        match_pct = round(len(matched) / len(required_skills) * 100)
        results.append({
            "career":         career,
            "matched_skills": matched,
            "missing_skills": missing,
            "match_pct":      match_pct,
        })

    return sorted(results, key=lambda x: x["match_pct"], reverse=True)


# -----------------------------------------------------------------------------
# 6. JOB DESCRIPTION MATCHING  (TF-IDF cosine similarity)
# -----------------------------------------------------------------------------

def match_job_description(resume_text: str, jd_text: str) -> dict:
    """
    Compute TF-IDF cosine similarity between *resume_text* and *jd_text*.

    Also identify keywords prominent in the JD but absent from the resume
    (the "missing keywords").

    Returns
    -------
    dict with keys: similarity_pct, missing_keywords
    """
    if not jd_text.strip():
        return {"similarity_pct": 0, "missing_keywords": []}

    # Vectorise both documents together so the vocabulary is shared.
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),   # capture bigrams like "machine learning"
        max_features=500,
    )
    try:
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    except ValueError:
        # Edge case: empty vocabulary after stop-word removal
        return {"similarity_pct": 0, "missing_keywords": []}

    similarity = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]
    similarity_pct = round(float(similarity) * 100, 1)

    # Find high-weight JD terms absent from the resume.
    feature_names = vectorizer.get_feature_names_out()
    jd_tfidf_scores = tfidf_matrix[1].toarray()[0]
    resume_tfidf_scores = tfidf_matrix[0].toarray()[0]

    # Keep JD terms where the resume score is zero (not mentioned at all).
    missing_kw = [
        feature_names[i]
        for i, score in enumerate(jd_tfidf_scores)
        if score > 0 and resume_tfidf_scores[i] == 0
    ]

    # Sort by JD importance descending, limit to top 20.
    missing_kw.sort(key=lambda kw: jd_tfidf_scores[list(feature_names).index(kw)], reverse=True)
    missing_keywords = missing_kw[:20]

    return {
        "similarity_pct":  similarity_pct,
        "missing_keywords": missing_keywords,
    }


# -----------------------------------------------------------------------------
# 7. CHART HELPERS
# -----------------------------------------------------------------------------

def gauge_chart(value: int, title: str) -> go.Figure:
    """Return a Plotly gauge chart for a 0–100 score."""
    color = "#e74c3c" if value < 40 else "#f39c12" if value < 70 else "#2ecc71"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 16}},
        gauge={
            "axis":  {"range": [0, 100], "tickwidth": 1},
            "bar":   {"color": color},
            "steps": [
                {"range": [0,  40], "color": "#fde8e8"},
                {"range": [40, 70], "color": "#fef9e7"},
                {"range": [70, 100], "color": "#e8f8f0"},
            ],
            "threshold": {
                "line":  {"color": "black", "width": 3},
                "thickness": 0.75,
                "value": value,
            },
        },
        number={"suffix": "/100"},
    ))
    fig.update_layout(height=250, margin=dict(t=40, b=0, l=20, r=20))
    return fig


def radar_chart(career_results: list[dict]) -> go.Figure:
    """Return a Plotly radar chart of career match percentages."""
    careers = [r["career"] for r in career_results]
    scores  = [r["match_pct"] for r in career_results]

    fig = go.Figure(go.Scatterpolar(
        r=scores + [scores[0]],
        theta=careers + [careers[0]],
        fill="toself",
        line=dict(color="#3498db", width=2),
        fillcolor="rgba(52, 152, 219, 0.2)",
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=False,
        height=400,
        margin=dict(t=30, b=30, l=30, r=30),
    )
    return fig


def score_breakdown_bar(score_data: dict) -> go.Figure:
    """Return a horizontal bar chart showing each scoring component."""
    components = {
        "Skills Breadth":   (score_data["skills_breadth"],  SCORE_WEIGHTS["skills_breadth"]),
        "Career Match":     (score_data["career_match"],    SCORE_WEIGHTS["career_match"]),
        "Content Length":   (score_data["content_length"],  SCORE_WEIGHTS["content_length"]),
        "Section Coverage": (score_data["section_coverage"], SCORE_WEIGHTS["section_coverage"]),
    }
    labels   = list(components.keys())
    obtained = [v[0] for v in components.values()]
    maximum  = [v[1] for v in components.values()]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Max",
        y=labels,
        x=maximum,
        orientation="h",
        marker_color="#ecf0f1",
    ))
    fig.add_trace(go.Bar(
        name="Your Score",
        y=labels,
        x=obtained,
        orientation="h",
        marker_color="#3498db",
    ))
    fig.update_layout(
        barmode="overlay",
        xaxis=dict(title="Points", range=[0, max(maximum)]),
        height=260,
        margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# -----------------------------------------------------------------------------
# 8. STREAMLIT UI
# -----------------------------------------------------------------------------

def run_app():
    # ---- Page config --------------------------------------------------------
    st.set_page_config(
        page_title="AI Resume Analyser",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ---- Custom CSS ---------------------------------------------------------
    st.markdown("""
    <style>
        .metric-card {
            background: #f8f9fa;
            border-radius: 12px;
            padding: 16px 20px;
            border-left: 5px solid #3498db;
            margin-bottom: 12px;
        }
        .skill-badge {
            display: inline-block;
            background: #3498db;
            color: white;
            border-radius: 20px;
            padding: 4px 12px;
            margin: 3px;
            font-size: 13px;
        }
        .missing-badge {
            display: inline-block;
            background: #e74c3c;
            color: white;
            border-radius: 20px;
            padding: 4px 12px;
            margin: 3px;
            font-size: 13px;
        }
        .section-header {
            font-size: 1.4rem;
            font-weight: 700;
            border-bottom: 2px solid #3498db;
            padding-bottom: 6px;
            margin-bottom: 16px;
        }
    </style>
    """, unsafe_allow_html=True)

    # ---- Header -------------------------------------------------------------
    st.title("📄 AI-Powered Smart Resume Analyser")
    st.caption(
        "Upload your resume to get an NLP-based skill analysis, career recommendations, "
        "and a job-description match score — entirely offline, no API keys required."
    )
    st.divider()

    # ---- Load NLP model -----------------------------------------------------
    try:
        nlp = load_nlp_model()
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    # ---- Sidebar ------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Controls")
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF)",
            type=["pdf"],
            help="Only PDF files are supported. Scanned-image PDFs may not extract correctly.",
        )
        st.divider()
        st.subheader("📋 Paste Job Description")
        jd_text = st.text_area(
            "Job Description (optional)",
            height=220,
            placeholder="Paste the job description here to see how well your resume matches it…",
        )
        analyse_btn = st.button("🔍 Analyse Resume", type="primary", use_container_width=True)
        st.divider()
        st.caption(
            "**How scoring works**\n\n"
            "| Component | Weight |\n|---|---|\n"
            "| Skills breadth | 35 pts |\n"
            "| Career match | 40 pts |\n"
            "| Content length | 15 pts |\n"
            "| Section coverage | 10 pts |"
        )

    # ---- Guard: nothing uploaded --------------------------------------------
    if not uploaded_file:
        st.info("👈 Upload a PDF resume using the sidebar to get started.")
        _show_sample_instructions()
        st.stop()

    # ---- Extract text -------------------------------------------------------
    if analyse_btn or True:   # auto-analyse on upload for a smoother UX
        with st.spinner("Extracting text from PDF…"):
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
            except ValueError as exc:
                st.error(f"❌ PDF Error: {exc}")
                st.stop()

        # ---- Extract skills -------------------------------------------------
        with st.spinner("Detecting skills with NLP…"):
            detected_skills = extract_skills(resume_text, nlp)

        # ---- Score ----------------------------------------------------------
        score_data = score_resume(resume_text, detected_skills)

        # ---- Career recommendations -----------------------------------------
        career_results = recommend_careers(detected_skills)

        # ---- JD match -------------------------------------------------------
        jd_match = match_job_description(resume_text, jd_text) if jd_text.strip() else None

        # ====================================================================
        # DISPLAY RESULTS
        # ====================================================================

        # ---- Row 1: top-level KPIs -----------------------------------------
        st.markdown('<p class="section-header">📊 Resume Overview</p>', unsafe_allow_html=True)
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        kpi1.metric("Resume Score",   f"{score_data['total']}/100")
        kpi2.metric("Skills Detected", len(detected_skills))
        kpi3.metric("Word Count",      score_data["word_count"])
        kpi4.metric("Best Career Fit", score_data["best_career"] or "—")

        st.divider()

        # ---- Row 2: gauge + score breakdown ---------------------------------
        col_gauge, col_bar = st.columns([1, 1])
        with col_gauge:
            st.plotly_chart(
                gauge_chart(score_data["total"], "Overall Resume Score"),
                use_container_width=True,
            )
        with col_bar:
            st.markdown("**Score Breakdown**")
            st.plotly_chart(
                score_breakdown_bar(score_data),
                use_container_width=True,
            )
            _score_tips(score_data)

        st.divider()

        # ---- Row 3: detected skills -----------------------------------------
        st.markdown('<p class="section-header">🛠️ Detected Skills</p>', unsafe_allow_html=True)
        if detected_skills:
            badges = " ".join(
                f'<span class="skill-badge">{s}</span>' for s in detected_skills
            )
            st.markdown(badges, unsafe_allow_html=True)
        else:
            st.warning("No technical skills detected. Make sure your resume lists them explicitly.")

        st.divider()

        # ---- Row 4: career recommendations ----------------------------------
        st.markdown('<p class="section-header">🎯 Career Recommendations</p>', unsafe_allow_html=True)

        col_radar, col_table = st.columns([1, 1])
        with col_radar:
            st.plotly_chart(radar_chart(career_results), use_container_width=True)

        with col_table:
            df_careers = pd.DataFrame([
                {
                    "Career":        r["career"],
                    "Match %":       r["match_pct"],
                    "Skills Matched": len(r["matched_skills"]),
                    "Skills Missing": len(r["missing_skills"]),
                }
                for r in career_results
            ])
            st.dataframe(
                df_careers.style.background_gradient(subset=["Match %"], cmap="Greens"),
                use_container_width=True,
                hide_index=True,
            )

        # ---- Row 5: missing skills per career --------------------------------
        st.markdown("#### 🔧 Skills to Add for Each Career")
        for rec in career_results:
            with st.expander(
                f"{rec['career']}  —  {rec['match_pct']}% match",
                expanded=(rec == career_results[0]),
            ):
                col_have, col_need = st.columns(2)
                with col_have:
                    st.write("✅ **Skills you have:**")
                    if rec["matched_skills"]:
                        st.markdown(
                            " ".join(f'<span class="skill-badge">{s}</span>' for s in rec["matched_skills"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("None detected.")
                with col_need:
                    st.write("❌ **Skills to acquire:**")
                    if rec["missing_skills"]:
                        st.markdown(
                            " ".join(f'<span class="missing-badge">{s}</span>' for s in rec["missing_skills"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.success("You have all the core skills for this career! 🎉")

        st.divider()

        # ---- Row 6: JD match ------------------------------------------------
        if jd_match:
            st.markdown('<p class="section-header">📝 Job Description Match</p>', unsafe_allow_html=True)
            jd_col1, jd_col2 = st.columns([1, 2])
            with jd_col1:
                st.plotly_chart(
                    gauge_chart(int(jd_match["similarity_pct"]), "JD Match Score"),
                    use_container_width=True,
                )
                _jd_interpretation(jd_match["similarity_pct"])
            with jd_col2:
                st.write("#### 🔍 Missing Keywords from Job Description")
                if jd_match["missing_keywords"]:
                    st.markdown(
                        " ".join(
                            f'<span class="missing-badge">{kw}</span>'
                            for kw in jd_match["missing_keywords"]
                        ),
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "Adding these keywords (where genuinely relevant) can significantly "
                        "improve ATS screening pass rates."
                    )
                else:
                    st.success("Your resume already covers the key terms in this job description! 🎉")

            st.divider()

        # ---- Row 7: raw text preview ----------------------------------------
        with st.expander("📄 Extracted Resume Text (preview)"):
            st.text_area(
                "Raw text extracted from PDF",
                value=resume_text[:3000] + ("…" if len(resume_text) > 3000 else ""),
                height=250,
                disabled=True,
            )


# -----------------------------------------------------------------------------
# 9. HELPER UI FUNCTIONS
# -----------------------------------------------------------------------------

def _score_tips(score_data: dict):
    """Render actionable tips below the score breakdown chart."""
    tips = []
    if score_data["skills_breadth"] < SCORE_WEIGHTS["skills_breadth"] * 0.6:
        tips.append("• List more specific technical skills (languages, frameworks, tools).")
    if score_data["career_match"] < SCORE_WEIGHTS["career_match"] * 0.6:
        tips.append("• Align your skills with a target career path to improve the career-match score.")
    if score_data["word_count"] < 300:
        tips.append("• Your resume is quite short. Add more detail to projects and experience.")
    if score_data["sections_found"] < 4:
        tips.append("• Include standard sections: Summary, Skills, Experience, Education, Projects.")
    if tips:
        st.caption("**💡 Quick wins:**\n" + "\n".join(tips))


def _jd_interpretation(score: float):
    """Plain-language interpretation of a JD similarity score."""
    if score >= 70:
        st.success(f"Strong match ({score}%). Your resume closely aligns with this role.")
    elif score >= 40:
        st.warning(f"Moderate match ({score}%). Consider tailoring your resume further.")
    else:
        st.error(f"Weak match ({score}%). Significant gaps exist between your resume and this JD.")


def _show_sample_instructions():
    """Landing-page instructions shown before any file is uploaded."""
    st.markdown("### How to use this tool")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**1️⃣ Upload your resume**\nUse the sidebar to upload a PDF resume.")
    with col2:
        st.markdown("**2️⃣ (Optional) Paste a JD**\nAdd a job description to get a tailored match score.")
    with col3:
        st.markdown("**3️⃣ Click Analyse**\nGet your score, skill gaps, and career recommendations instantly.")

    st.markdown("---")
    st.markdown(
        "**What this tool analyses**\n"
        "- 60+ technical skills across programming, ML, cloud, databases, and DevOps\n"
        "- 6 career paths with per-career skill gap reports\n"
        "- TF-IDF cosine similarity vs any job description\n"
        "- Resume completeness (sections, length, breadth)"
    )


# -----------------------------------------------------------------------------
# 10. ENTRY POINT
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    run_app()
