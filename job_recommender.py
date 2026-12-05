import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import pdfplumber
import re
import io

# ── Data ──────────────────────────────────────────────────────────────────────
df = pd.read_csv(r"job_title_des.csv\job_title_des.csv", index_col=0)
df = df.dropna(subset=["Job Description"]).reset_index(drop=True)

# ── TF-IDF ────────────────────────────────────────────────────────────────────
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df["Job Description"])

# ── Sentence Embeddings ───────────────────────────────────────────────────────
# all-MiniLM-L6-v2: fast, lightweight, strong semantic understanding
_model = SentenceTransformer("all-MiniLM-L6-v2")
_corpus_embeddings = _model.encode(
    df["Job Description"].tolist(), show_progress_bar=True, convert_to_numpy=True
)


# ── CV / PDF helpers ─────────────────────────────────────────────────────────
# Common tech skills to highlight in the CV summary panel
_SKILL_KEYWORDS = [
    "python","java","javascript","typescript","c++","c#","go","ruby","php","swift","kotlin","scala",
    "react","angular","vue","node","django","flask","spring","fastapi","express",
    "sql","mysql","postgresql","mongodb","redis","elasticsearch","sqlite",
    "aws","azure","gcp","docker","kubernetes","terraform","ansible","jenkins","ci/cd",
    "machine learning","deep learning","nlp","tensorflow","pytorch","keras","scikit-learn",
    "pandas","numpy","spark","hadoop","kafka","airflow",
    "html","css","rest","graphql","microservices","linux","git","agile","scrum",
    "flutter","android","ios","objective-c","wordpress","php","laravel","devops",
]

# CV validation signal words — grouped by category so one strong section is enough
_CV_SIGNALS = [
    # personal / contact section
    "email", "phone", "address", "linkedin", "github", "portfolio",
    # career sections
    "experience", "work experience", "employment", "internship",
    "education", "qualification", "degree", "university", "college", "bachelor", "master", "phd",
    "skills", "technical skills", "core competencies", "expertise",
    "projects", "certifications", "achievements", "awards", "publications",
    "objective", "summary", "profile", "career objective", "professional summary",
    "references", "hobbies", "languages", "volunteer",
    # job-hunt phrases
    "years of experience", "responsible for", "developed", "managed", "led",
    "collaborated", "implemented", "designed", "built", "deployed",
]

_MIN_CV_SIGNALS  = 4    # must match at least this many signal phrases
_MIN_CV_WORDS    = 80   # must have at least this many words


def extract_cv_text(pdf_bytes: bytes) -> str:
    """Extract all text from a PDF given its raw bytes."""
    text_parts = []
    with io.BytesIO(pdf_bytes) as buf, pdfplumber.open(buf) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return " ".join(text_parts)


def validate_cv(text: str) -> tuple[bool, str, int]:
    """
    Returns (is_valid, reason_message, matched_signal_count).
    Checks word count and how many CV-specific signal phrases appear.
    """
    word_count = len(text.split())
    if word_count < _MIN_CV_WORDS:
        return False, f"The PDF has only {word_count} words — too short to be a CV/resume.", 0

    lower = text.lower()
    matched = [s for s in _CV_SIGNALS if re.search(r'\b' + re.escape(s) + r'\b', lower)]
    count   = len(matched)

    if count < _MIN_CV_SIGNALS:
        return (
            False,
            f"This PDF doesn't look like a CV or resume — only {count} of {_MIN_CV_SIGNALS} "
            f"required resume sections were detected (e.g. experience, education, skills). "
            f"Please upload your actual CV/resume.",
            count,
        )
    return True, f"Looks like a valid CV/resume ({count} resume sections detected).", count


def extract_skills(text: str) -> list[str]:
    """Return sorted list of recognised skill keywords found in the text."""
    lower = text.lower()
    return sorted({kw for kw in _SKILL_KEYWORDS if re.search(r'\b' + re.escape(kw) + r'\b', lower)})


# ── Generic reusable TF-IDF search ───────────────────────────────────────────
def tfidf_search(
    data: pd.DataFrame,
    text_col: str,
    query: str,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Generic TF-IDF cosine-similarity search over any DataFrame column.

    Parameters
    ----------
    data     : DataFrame containing the text corpus
    text_col : name of the column holding the text to match against
    query    : free-text query string
    top_n    : number of top results to return

    Returns
    -------
    DataFrame with all original columns plus a 'Score (%)' column (0–100),
    indexed 1 … top_n.
    """
    corpus = data[text_col].fillna("").tolist()
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vec.fit_transform(corpus)
    query_vec = vec.transform([query])
    scores = cosine_similarity(query_vec, matrix).flatten()
    top_idx = scores.argsort()[::-1]
    top_idx = top_idx[:top_n]
    out = data.iloc[top_idx].copy()
    out["Score (%)"] = (scores[top_idx] * 100).round(2)
    out.index = range(1, top_n + 1)
    return out


# ── Recommenders ──────────────────────────────────────────────────────────────
def recommend_tfidf(query: str, top_n: int = 5) -> pd.DataFrame:
    """Job-specific wrapper — delegates to tfidf_search, keeps Score in 0-1 range."""
    result = tfidf_search(df, "Job Description", query, top_n)
    out = result[["Job Title"]].copy()
    out["Score"] = (result["Score (%)"] / 100).round(4)
    out.index = result.index
    return out


def recommend_embeddings(query: str, top_n: int = 5) -> pd.DataFrame:
    query_vec = _model.encode([query], convert_to_numpy=True)
    scores = cosine_similarity(query_vec, _corpus_embeddings).flatten()
    top_idx = scores.argsort()[::-1]
    top_idx = top_idx[:top_n]
    out = df.iloc[top_idx][["Job Title"]].copy()
    out["Score"] = scores[top_idx].round(4)
    out.index = range(1, top_n + 1)
    return out


# ── CLI side-by-side comparison ───────────────────────────────────────────────
if __name__ == "__main__":
    query = """
    Looking for a Python developer with experience in machine learning,
    deep learning frameworks like TensorFlow and PyTorch, data analysis,
    and cloud deployment on AWS.
    """
    tfidf_res = recommend_tfidf(query)
    embed_res = recommend_embeddings(query)

    tfidf_res.columns   = ["Job Title (TF-IDF)",     "TF-IDF Score"]
    embed_res.columns   = ["Job Title (Embeddings)",  "Embedding Score"]

    comparison = pd.concat([tfidf_res, embed_res], axis=1)
    print(f"\nQuery: {query.strip()}\n")
    print(comparison.to_string())
