# CareerMate – AI-Powered Career & Placement FAQ Chatbot

**Repository:** `CodeAlpha_CareerMate`

CareerMate is an NLP-based conversational FAQ retrieval chatbot built using **Python**, **NLTK**, **scikit-learn**, and **Streamlit** for the **CodeAlpha AI Internship**. It helps college students and freshers find fast, practical guidance on campus placements, internships, resume building, interviews, and technical career skills using local NLP preprocessing and TF-IDF similarity matching—without external generative AI APIs or databases.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [How the Chatbot Works](#how-the-chatbot-works)
- [Project Folder Structure](#project-folder-structure)
- [Application Screenshots](#application-screenshots)
- [Installation and Setup (Windows PowerShell)](#installation-and-setup-windows-powershell)
- [Running the Application](#running-the-application)
- [Testing and QA Results](#testing-and-qa-results)
- [Future Enhancements](#future-enhancements)
- [Team Members](#team-members)
- [Conclusion](#conclusion)

---

## Problem Statement

Students preparing for campus placements and early-career internships frequently have recurring questions about resumes, ATS formatting, aptitude rounds, cold outreach, interviews, and core technical skills. Searching across scattered resources is time-consuming, while static FAQ pages fail to handle natural variations in how beginners phrase the same question. CareerMate solves this with a clean conversational interface powered by NLP text normalization and similarity-based FAQ retrieval.

---

## Project Objectives

- Curate a structured, beginner-friendly JSON dataset of career and placement FAQs across core student topics.
- Preprocess user questions and FAQ entries consistently using NLTK normalization, stopword filtering, and lemmatization.
- Match user queries to the most relevant FAQ using TF-IDF vectorization and cosine similarity, with safeguards against out-of-vocabulary false positives.
- Provide friendly conversational responses for greetings, thanks, farewells, and help requests, plus safe fallback handling when confidence is low.
- Deliver a clean, responsive, easy-to-use Streamlit chat interface with topic browsing and persistent session history.

---

## Key Features

- **Curated Career FAQ Knowledge Base (`data/faqs.json`):** 35 FAQs evenly distributed across 5 categories (7 per category), with 4 alternative phrasings per FAQ (`175` total searchable question phrasings):
  1. `Placement Preparation`
  2. `Internships`
  3. `Resume Building`
  4. `Interview Preparation`
  5. `Technical & Career Skills`
- **Domain-Aware NLP Preprocessing (`src/preprocessor.py`):** Lowercasing, punctuation/whitespace normalization, NLTK tokenization, English stopword removal, and verb-then-noun lemmatization—while preserving uppercase `IT` and domain terms (`ATS`, `AI`, `HR`, `CV`, `ML`, `CGPA`, `SQL`, `API`, `DSA`, `OOP`, `DBMS`, `OS`, `CS`, `PDF`, `GPA`).
- **Reliable FAQ Matching & Safeguards (`src/matcher.py`):**
  - Exact-message conversational intent handling (`Hi`, `Hello`, `Hey`, `Good morning/afternoon/evening`, `Thanks`, `Thank you`, `Bye`, `Goodbye`, `What can you do?`, `What can I ask you?`) while passing mixed greeting-plus-question inputs (e.g., `"Hi, how do I prepare for placements?"`) to the FAQ matcher.
  - Out-of-vocabulary (OOV) coverage filtering (`min_vocab_coverage = 0.55`) excluding numeric and alphanumeric tokens from the denominator so queries containing numbers (e.g., `"7.5 CGPA"`, `"2026"`) still match while unrelated queries are rejected.
  - Generic single-word guard preventing ambiguous one-word inputs (e.g., `"best"`, `"help"`) from returning misleading answers while preserving specific career keywords (e.g., `"resume"`, `"internship"`).
- **Modern Streamlit Chat Interface (`app.py`, `.streamlit/config.toml`):**
  - Navy blue, white, and subtle purple native Streamlit theme.
  - Sidebar with **New chat** reset button, interactive **FAQ categories** browser populated dynamically from `data/faqs.json`, and project info.
  - Starter question pills (`st.pills`), chat bubbles (`st.chat_message`), `st.chat_input`, loading spinner, category badges (`st.badge`), and session-based chat history (`st.session_state`).

---

## Technologies Used

- **Python** (`3.12.10` tested) — Core language and standard library (`json`, `pathlib`, `re`, `unittest`)
- **Streamlit** (`1.67.0` tested) — Web chat user interface, native theming, and session state management
- **NLTK** (`3.10.4` tested) — Word tokenization (`punkt`, `punkt_tab`), English `stopwords`, and `WordNetLemmatizer` (`wordnet`, `omw-1.4`)
- **scikit-learn** (`1.9.1` tested) — `TfidfVectorizer` and `cosine_similarity`
- **JSON** — Structured FAQ dataset storage (`data/faqs.json`)

> **Note:** CareerMate runs completely locally using NLTK, TF-IDF, and cosine similarity. It does **not** use external generative AI APIs, LLMs, or external databases.

---

## How the Chatbot Works

1. **Conversational Intent Check:**  
   When a user submits a message, `FAQMatcher.match()` normalizes the text using `clean_text()` and checks whether the **entire** message matches a known greeting, thank-you, farewell, or help phrase. Mixed inputs such as `"Hi, how do I prepare for placements?"` bypass this step and proceed to NLP matching.

2. **NLTK Preprocessing (`src/preprocessor.py`):**
   - Checks locally for required NLTK datasets (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) once per session and downloads only missing ones.
   - Replaces punctuation with spaces, normalizes whitespace, and tokenizes with `word_tokenize`.
   - Protects uppercase `IT` and domain acronyms (e.g., `ATS`, `CGPA`, `SQL`) from distortion, removes English stopwords (including lowercase `"it"`), and applies verb-then-noun WordNet lemmatization.

3. **Input Guards & OOV Coverage Check (`src/matcher.py`):**
   - Empty, invalid (`None`), whitespace-only, stopword-only, or pure-numeric queries safely return the fallback message (`score = 0.0`).
   - Single-token generic words (e.g., `"best"`, `"good"`, `"question"`) return the fallback message instead of an arbitrary FAQ.
   - Numeric-only and alphanumeric tokens (e.g., `2026`, `7.5`, `2nd`) are excluded when computing vocabulary coverage (`calculate_vocab_coverage`), and queries with fewer than `55%` (`min_vocab_coverage = 0.55`) known tokens in `vectorizer.vocabulary_` return the fallback message.

4. **TF-IDF Vectorization & Cosine Similarity:**
   - At startup (cached in Streamlit via `@st.cache_resource`), `FAQMatcher` preprocesses all `175` canonical and alternative questions from `data/faqs.json` and fits a `TfidfVectorizer`.
   - Each valid query is transformed into a TF-IDF vector, compared against all `175` phrasing vectors via `cosine_similarity`, clamped to `[0.0, 1.0]`, and aggregated by taking the maximum score per parent FAQ.

5. **Threshold & Fallback Handling:**
   - If the highest FAQ score meets or exceeds `threshold = 0.20`, CareerMate returns the matched FAQ answer and displays its category badge in the UI.
   - If the score is below `0.20`, CareerMate returns a friendly fallback prompt guiding the user to rephrase or explore the five supported career topics.

---

## Project Folder Structure

```text
CodeAlpha_CareerMate/
├── .streamlit/
│   └── config.toml          # Native navy, white, and purple Streamlit theme
├── data/
│   └── faqs.json            # 35 curated FAQs across 5 career categories
├── src/
│   ├── __init__.py          # Marks src as a Python package
│   ├── preprocessor.py      # NLTK text cleaning, stopword filtering, and lemmatization
│   └── matcher.py           # Conversational intents, OOV coverage, TF-IDF & cosine similarity
├── tests/
│   └── test_matcher.py      # Automated unittest suite (32 tests)
├── app.py                   # Streamlit chat interface and sidebar topic browser
├── requirements.txt         # Direct project dependencies (streamlit, nltk, scikit-learn)
├── .gitignore               # Python virtual environment and cache ignore rules
└── README.md                # Project documentation
```

---

## Application Screenshots

> Place captured screenshots in the `screenshots/` directory using the paths below to display them on GitHub.

### Home & Welcome Screen
![CareerMate Home Screen](screenshots/home.png)

### Interactive Chat Conversation
![CareerMate Chat Interface](screenshots/chat.png)

### Sidebar FAQ Categories Browser
![CareerMate FAQ Categories](screenshots/categories.png)

---

## Installation and Setup (Windows PowerShell)

### Prerequisites
- Python 3.10 or higher (verified on Python 3.12.10)
- Git (optional, for cloning the repository)

### Step-by-Step Setup

1. **Clone the repository and open the project folder:**

   ```powershell
   git clone https://github.com/Sandhiya182008/CodeAlpha_CareerMate.git
   cd CodeAlpha_CareerMate
   ```

2. **Create and activate a Python virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks script execution in the current session, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first, then activate `.venv`.

3. **Install the required packages:**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Download NLTK data (optional pre-download):**  
   `src/preprocessor.py` automatically downloads missing NLTK packages (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) on first run. To pre-download them manually:

   ```powershell
   python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4')]"
   ```

---

## Running the Application

1. Activate the virtual environment in the project root directory:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Launch the Streamlit application using Python's module runner:

   ```powershell
   python -m streamlit run app.py
   ```

3. Open the local URL displayed in the terminal (usually `http://localhost:8501`) in your web browser.

---

## Testing and QA Results

### Running Automated Unit Tests

Run the built-in `unittest` suite from the project root with the virtual environment activated:

```powershell
python -B -m unittest discover -s tests -v
```

### Verification Summary

- **Automated Unit Tests (`tests/test_matcher.py`):** **32/32 passed** (`Ran 32 tests in 4.579s — OK`), covering text cleaning, punctuation and whitespace handling, acronym preservation (`ATS`, uppercase `IT`), lowercase `"it"` stopword removal, invalid/empty inputs, dataset validation (`35` FAQs, `175` phrasings), similarity score clamping, conversational intents, mixed greeting-plus-FAQ routing, numeric token exclusion, generic single-word rejection, and single-word career queries.
- **Targeted 25-Query QA Benchmark (curated evaluation set, not universal accuracy):**
  - **Career-query benchmark:** `18/20` (`90%`) across exact, alternative, paraphrased, and differently worded queries from all 5 categories.
  - **Unrelated-query fallback:** `5/5` (`100%`) safely routed to fallback.
  - **Overall benchmark:** `23/25` (`92%` on this 25-query evaluation set).
- **Edge-Case Evaluation:** **24/24 passed** with zero unhandled exceptions across empty inputs, whitespace, random symbols/gibberish, unrelated topics, long queries, spelling-mistake fallback, repeated words, numbers in career queries, pure numbers, and single-word queries.
- **Frontend Integration Checks:** Streamlit `AppTest` and headless server smoke checks completed successfully, verifying initial load, all 5 sidebar categories, sidebar FAQ clicks, starter pills, `chat_input` valid/unrelated/greeting flows, chat history persistence, and **New chat** reset behavior.

---

## Future Enhancements

- Add lightweight fuzzy matching or typo correction (e.g., `difflib.get_close_matches` against the TF-IDF vocabulary) so queries with minor spelling mistakes still match relevant FAQs.
- Expand `data/faqs.json` with additional domain-specific phrasings to reduce overlap between closely related questions (such as low-CGPA placement eligibility vs. explaining low grades in interviews).
- Support exporting chat transcripts or bookmarking helpful FAQs during a session.
- Add optional local semantic embeddings for deeper paraphrase understanding.

---


## Team Members

- **Sandhiya A** – Project Developer

*(Developed as part of the CodeAlpha AI Internship.)*

---

## Conclusion

CareerMate demonstrates how a clean, modular Python architecture combining NLTK preprocessing, TF-IDF vectorization, cosine similarity, OOV coverage safeguards, and Streamlit can deliver a practical, maintainable Career & Placement FAQ Chatbot without external AI APIs or heavy infrastructure.

## Application Screenshots

### Home Page
![CareerMate Home](screenshots/home.png)

### Chatbot Response
![CareerMate Chat](screenshots/chat.png)

### FAQ Categories
![CareerMate Categories](screenshots/categories.png)

