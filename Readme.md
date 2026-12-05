# 💼 AI Job Recommender

A content-based job recommendation system built with Python and Streamlit. It matches a user's skills or CV/resume against a dataset of real job postings using two different AI approaches — TF-IDF keyword matching and Sentence Embeddings semantic search — and displays results side by side for comparison.

---

## 🚀 How to Run

```bash
streamlit run app.py
```

Make sure all dependencies are installed first:

```bash
pip install streamlit pandas scikit-learn sentence-transformers pdfplumber
```

---

## 📁 Project Structure

```
AI_Project/
├── app.py                        # Streamlit web application (UI)
├── job_recommender.py            # Core logic: models, CV parsing, validation
├── job_title_des.csv/
│   └── job_title_des.csv         # Dataset of job postings (Job Title + Job Description)
└── README.md                     # Project documentation
```

---

## ✨ Features

### ✍️ Tab 1 — Manual Query
- Type or paste any job description or list of skills
- Get top N matching jobs ranked by both TF-IDF and Sentence Embeddings
- Results shown side by side with visual score bars
- Full comparison table at the bottom

### 📄 Tab 2 — CV / Resume Upload
- Upload your CV or resume as a PDF (max 10 MB)
- **3-layer validation** before any processing:
  1. File size check — rejects PDFs over 10 MB
  2. Text extraction check — catches scanned/image-based PDFs
  3. CV content check — detects if the PDF is actually a CV/resume or something else (invoice, article, book, etc.)
- Extracted text viewer (expandable)
- Detected skills shown as coloured badge pills
- Keyword match count table — how many of your skills appear in each job
- AI-powered job recommendations using both models on your full CV text

---

## 🤖 How the Recommendation Works

### Model 1 — TF-IDF (Term Frequency-Inverse Document Frequency)
- Converts job descriptions and the query into sparse numerical vectors based on word frequency
- Finds jobs that share the most **exact keywords** with your input
- Fast but misses synonyms and context (e.g. "ML" won't match "machine learning")

### Model 2 — Sentence Embeddings (all-MiniLM-L6-v2)
- Uses a pre-trained transformer model to convert text into dense 384-dimension vectors
- Understands **meaning and context**, not just word overlap
- A query about "building APIs" will match jobs mentioning "REST services" or "backend development"
- Slower on first load (model download) but cached for subsequent queries

### Similarity Scoring
Both models use **cosine similarity** to score how close the query vector is to each job description vector. Score ranges from 0 (no match) to 1 (identical). Results are ranked highest to lowest.

---

## 📋 CV Validation Logic

When a PDF is uploaded, the system runs 3 guards before processing:

| Guard | What it checks | Response if failed |
|-------|---------------|-------------------|
| File size | PDF must be under 10 MB | Error with file size shown |
| Text extraction | PDF must contain extractable text | Error suggesting it may be scanned |
| CV content | Must match ≥ 4 resume signal phrases and have ≥ 80 words | Error with explanation + what a valid CV should contain |

**Resume signal phrases** checked include: `experience`, `education`, `skills`, `degree`, `university`, `certifications`, `projects`, `linkedin`, `objective`, `summary`, `responsible for`, `developed`, `managed`, and 20+ more.

---

## 📚 Libraries Used

| Library | Version | Purpose |
|---------|---------|---------|
| **streamlit** | 1.44.1 | Web application framework — builds the entire UI including tabs, file uploader, sliders, buttons, and data tables |
| **pandas** | — | Data loading and manipulation — reads the CSV dataset, builds result DataFrames, handles sorting and indexing |
| **scikit-learn** | — | TF-IDF vectorization (`TfidfVectorizer`) and cosine similarity (`cosine_similarity`) for the keyword-based model |
| **sentence-transformers** | 5.6.0 | Loads the `all-MiniLM-L6-v2` pre-trained transformer model to generate semantic sentence embeddings |
| **pdfplumber** | — | Extracts raw text from uploaded PDF files page by page |
| **numpy** | — | Handles numerical array operations for embedding vectors and similarity score computation |
| **re** | built-in | Regular expressions for whole-word skill keyword matching in CV text |
| **io** | built-in | Wraps raw PDF bytes into a file-like object so pdfplumber can read them without saving to disk |

---

## 🗂️ Dataset

**File:** `job_title_des.csv/job_title_des.csv`

| Column | Description |
|--------|-------------|
| `Job Title` | Role name (e.g. Machine Learning, Flutter Developer, DevOps Engineer) |
| `Job Description` | Full job posting text including responsibilities, requirements, and skills |

- ~100+ job postings across roles like Machine Learning, Software Engineer, Java Developer, DevOps Engineer, iOS Developer, Flutter Developer, PHP Developer, WordPress Developer, Django Developer, JavaScript Developer, Node.js Developer, Full Stack Developer, Database Administrator, Network Administrator, Backend Developer, and more.

---

## 🔍 Skill Keywords Detected from CV

The system scans uploaded CVs for 60+ tech skills across these categories:

- **Languages:** Python, Java, JavaScript, TypeScript, C++, C#, Go, Ruby, PHP, Swift, Kotlin, Scala
- **Frontend:** React, Angular, Vue, HTML, CSS
- **Backend:** Node, Django, Flask, Spring, FastAPI, Express, Laravel
- **Databases:** SQL, MySQL, PostgreSQL, MongoDB, Redis, Elasticsearch, SQLite
- **Cloud & DevOps:** AWS, Azure, GCP, Docker, Kubernetes, Terraform, Ansible, Jenkins, CI/CD
- **ML / Data:** Machine Learning, Deep Learning, NLP, TensorFlow, PyTorch, Keras, Scikit-learn, Pandas, NumPy, Spark, Hadoop, Kafka, Airflow
- **Other:** REST, GraphQL, Microservices, Linux, Git, Agile, Scrum, Flutter, Android, iOS, WordPress, DevOps

---

## 💡 Example Queries

**Manual Query:**
```
Python developer with 3 years experience in Django, REST APIs,
PostgreSQL, Docker, and AWS deployment.
```

**CV Upload:**
Upload any `.pdf` CV/resume and the system will automatically extract your skills and find the best matching jobs from the dataset.

---

## ⚙️ Model Details

| Property | TF-IDF | Sentence Embeddings |
|----------|--------|-------------------|
| Vector size | Up to 5000 features | 384 dimensions |
| Matching type | Keyword overlap | Semantic meaning |
| Speed | Very fast | Slower (first load only) |
| Handles synonyms | ❌ No | ✅ Yes |
| Understands context | ❌ No | ✅ Yes |
| Model source | scikit-learn | HuggingFace `all-MiniLM-L6-v2` |
