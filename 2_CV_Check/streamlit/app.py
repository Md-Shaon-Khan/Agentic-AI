from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pypdf import PdfReader

load_dotenv()  # searches this folder and its parents for .env

MODEL_NAME = "gemma-4-31b-it"
# app.py is in 2_CV_Check/streamlit/, cv_check.txt is one level up
DEFAULT_CV = Path(__file__).resolve().parent.parent / "cv_check.txt"

ANALYSIS_PROMPT = """
Act as a strict, ruthless technical hiring manager. Ignore formatting differences and evaluate this CV with zero sugarcoating.
Keep it short: 4-5 lines per section at most.
Output only:
1. **Strengths:** Hard evidence that genuinely stands out.
2. **Vulnerabilities:** Weaknesses, missing metrics, vague claims, skill bloat, or rejection triggers.

CV:
{cv_text}
"""

VERDICT_PROMPT = """
Act as a strict, ruthless technical hiring manager.
Based on the CV analysis below, output only, with no introduction and without repeating the analysis:
1. **Verdict:** Pass/Reject for an internship and for a junior role, in one line.
2. **Top 3 Fixes:** The 3 most critical fixes, one line each.

CV analysis results:
{analysis}
"""


@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model=MODEL_NAME)


def read_uploaded_cv(uploaded_file):
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.getvalue().decode("utf-8", errors="replace")


st.set_page_config(page_title="CV Check", page_icon="📄")
st.title("📄 Ruthless CV Checker")
st.caption(f"Model: {MODEL_NAME}")

# ---------- 1. Load the CV ----------
uploaded_file = st.file_uploader("Upload your CV", type=["txt", "pdf"])

cv_text = ""
if uploaded_file:
    try:
        cv_text = read_uploaded_cv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
elif DEFAULT_CV.exists():
    cv_text = DEFAULT_CV.read_text(encoding="utf-8", errors="replace")
    st.info("No file uploaded, so cv_check.txt is being used.")

if cv_text.strip():
    with st.expander("Preview CV text"):
        st.text(cv_text)
elif uploaded_file:
    st.warning("No text found. A scanned (image-only) PDF will not work.")

# Remove old results if the CV has changed
if st.session_state.get("cv_text") != cv_text:
    st.session_state.cv_text = cv_text
    st.session_state.pop("analysis", None)
    st.session_state.pop("verdict", None)

# ---------- 2. Evaluate ----------
if st.button("Evaluate CV", type="primary", disabled=not cv_text.strip()):
    st.session_state.pop("analysis", None)
    st.session_state.pop("verdict", None)
    try:
        llm = get_llm()
        with st.spinner("Analyzing strengths and vulnerabilities..."):
            prompt = ANALYSIS_PROMPT.format(cv_text=cv_text)
            st.session_state.analysis = llm.invoke(prompt).text
        with st.spinner("Preparing verdict and fixes..."):
            prompt = VERDICT_PROMPT.format(analysis=st.session_state.analysis)
            st.session_state.verdict = llm.invoke(prompt).text
    except Exception as e:
        st.error(f"Model call failed: {e}")

# ---------- 3. Show results ----------
if "analysis" in st.session_state:
    st.subheader("Analysis")
    st.markdown(st.session_state.analysis)

if "verdict" in st.session_state:
    st.subheader("Verdict & Top 3 Fixes")
    st.markdown(st.session_state.verdict)

    report = (
        f"# CV Review\n\n## Analysis\n\n{st.session_state.analysis}\n\n"
        f"## Verdict & Top 3 Fixes\n\n{st.session_state.verdict}\n"
    )
    st.download_button("Download report", report, file_name="cv_review.md")