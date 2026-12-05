import re
import streamlit as st
import pandas as pd
from job_recommender import (
    recommend_tfidf, recommend_embeddings,
    extract_cv_text, extract_skills, validate_cv, df
)

MAX_PDF_MB = 10

st.set_page_config(page_title="Job Recommender", page_icon="💼", layout="wide")
st.title("💼 Job Recommender")

# ── shared helpers ─────────────────────────────────────────────────────────────
def score_bar(score: float) -> str:
    filled = int(score * 20)
    return "█" * filled + "░" * (20 - filled) + f"  {score:.4f}"

def show_results(tfidf_res: pd.DataFrame, embed_res: pd.DataFrame):
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 TF-IDF  *(keyword overlap)*")
        for rank, row in tfidf_res.iterrows():
            st.markdown(f"**{rank}. {row['Job Title']}**")
            st.caption(score_bar(row["Score"]))
    with col2:
        st.subheader("🧠 Sentence Embeddings  *(semantic meaning)*")
        for rank, row in embed_res.iterrows():
            st.markdown(f"**{rank}. {row['Job Title']}**")
            st.caption(score_bar(row["Score"]))
    st.divider()
    st.subheader("📋 Side-by-side Table")
    t = tfidf_res.copy(); t.columns = ["Job Title (TF-IDF)",     "TF-IDF Score"]
    e = embed_res.copy(); e.columns = ["Job Title (Embeddings)", "Embedding Score"]
    st.dataframe(pd.concat([t, e], axis=1), use_container_width=True)

def count_matches(jd: str, skills: list) -> int:
    lower = jd.lower()
    return sum(1 for s in skills if re.search(r'\b' + re.escape(s) + r'\b', lower))

# ── tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["✍️ Manual Query", "📄 Upload CV / Resume"])

# ── TAB 1 ──────────────────────────────────────────────────────────────────────
with tab1:
    st.caption("Paste any job description or skill summary and compare both models.")
    query  = st.text_area("Job Description / Skills", height=180,
                          placeholder="e.g. Python developer with ML experience, TensorFlow, AWS...")
    top_n1 = st.slider("Number of results", 3, 10, 5, key="s1")

    if st.button("🔍 Find Matching Jobs", use_container_width=True, key="b1"):
        if not query.strip():
            st.warning("Please enter a description first.")
        else:
            with st.spinner("Running both models..."):
                show_results(recommend_tfidf(query, top_n1),
                             recommend_embeddings(query, top_n1))

# ── TAB 2 ──────────────────────────────────────────────────────────────────────
with tab2:
    st.caption("Upload your CV/Resume as a PDF (max 10 MB). We extract your text & skills, then recommend matching jobs.")

    uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
    top_n2   = st.slider("Number of results", 3, 10, 5, key="s2")

    if uploaded is not None:
        size_mb = uploaded.size / (1024 * 1024)

        # ── guard 1: file size ─────────────────────────────────────────────────
        if size_mb > MAX_PDF_MB:
            st.error(f"❌ File is {size_mb:.1f} MB — please upload a PDF under {MAX_PDF_MB} MB.")

        else:
            with st.spinner("Extracting text from PDF..."):
                cv_text = extract_cv_text(uploaded.read())

            # ── guard 2: empty / scanned PDF ───────────────────────────────────
            if not cv_text.strip():
                st.error("❌ Could not extract any text. The PDF may be scanned or image-based.")

            else:
                # ── guard 3: CV/resume validation ──────────────────────────────
                is_cv, reason, signal_count = validate_cv(cv_text)

                if not is_cv:
                    st.error(f"❌ **This doesn't appear to be a CV or resume.**\n\n{reason}")
                    st.warning(
                        "⚠️ You uploaded a PDF that looks like something else "
                        "(e.g. a book, invoice, article, or report)."
                    )
                    st.info(
                        "💡 **A valid CV/resume should contain sections like:**\n"
                        "- Personal details (name, email, phone)\n"
                        "- Work Experience / Employment History\n"
                        "- Education / Qualifications\n"
                        "- Skills / Technical Skills\n"
                        "- Projects / Certifications\n\n"
                        "Please upload your actual CV or resume PDF."
                    )

                # ── valid CV: proceed ──────────────────────────────────────────
                else:
                    skills = extract_skills(cv_text)

                    st.success(
                        f"✅ Valid CV detected — **{len(cv_text.split())} words** extracted "
                        f"from **{uploaded.name}** ({signal_count} resume sections found)"
                    )

                    with st.expander("📝 View extracted CV text", expanded=False):
                        st.text_area("Raw text", cv_text, height=250, disabled=True)

                    st.subheader("🛠️ Detected Skills & Keywords")
                    if skills:
                        badges = " ".join(
                            f'<span style="background:#1f77b4;color:white;padding:3px 10px;'
                            f'border-radius:12px;margin:3px;display:inline-block;font-size:0.85rem">'
                            f'{s}</span>'
                            for s in skills
                        )
                        st.markdown(badges, unsafe_allow_html=True)
                    else:
                        st.info("No common tech skills detected — recommendations will still run on full CV text.")

                    st.divider()

                    if skills:
                        st.subheader("🔑 Keyword Match Count per Job")
                        match_df = df[["Job Title"]].copy()
                        match_df["Keyword Matches"] = df["Job Description"].apply(
                            lambda jd: count_matches(jd, skills)
                        )
                        match_df = (match_df.sort_values("Keyword Matches", ascending=False)
                                            .head(top_n2)
                                            .reset_index(drop=True))
                        match_df.index += 1
                        st.dataframe(match_df, use_container_width=True)
                        st.divider()

                    st.subheader("🤖 AI-Powered Job Recommendations from Your CV")
                    with st.spinner("Running both models on your CV..."):
                        show_results(recommend_tfidf(cv_text, top_n2),
                                     recommend_embeddings(cv_text, top_n2))
