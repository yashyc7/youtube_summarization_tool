import streamlit as st
from services.pipeline import run_pipeline

st.set_page_config(page_title="YouTube RAG Summarizer")

st.title("YouTube Summarization Tool (RAG)")

# -------------------------
# 1. UI INPUTS (cheap)
# -------------------------
with st.form("input_form"):
    youtube_url = st.text_input("Enter YouTube URL")
    query = st.text_input("Enter question")
    submitted = st.form_submit_button("Ask")

# -------------------------
# 2. CONTROL LOGIC
# -------------------------
if submitted and youtube_url:
    st.session_state["run"] = True
    st.session_state["youtube_url"] = youtube_url

# -------------------------
# 3. HEAVY PROCESSING
# -------------------------
if st.session_state.get("run"):
    with st.spinner("Processing…"):
        result = run_pipeline(st.session_state["youtube_url"],query)

    st.session_state["result"] = result
    st.session_state["run"] = False

# -------------------------
# 4. OUTPUT (cheap)
# -------------------------
if "result" in st.session_state:
    st.subheader("Summary")
    st.write(st.session_state["result"])
