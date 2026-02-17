import streamlit as st
from services.pipeline import run_pipeline

st.set_page_config(
    page_title="YouTube RAG Summarizer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
        .main-header {
            text-align: center;
            color: #FF0000;
            font-size: 2.5em;
            font-weight: bold;
            margin-bottom: 0.5em;
        }
        .subtitle {
            text-align: center;
            color: #666;
            font-size: 1.1em;
            margin-bottom: 2em;
        }
        .stButton > button {
            width: 100%;
            padding: 0.75em;
            font-size: 1.1em;
            font-weight: bold;
        }
    </style>
    <div class="main-header">🎬 YouTube RAG Summarizer</div>
    <div class="subtitle">Extract insights from YouTube videos using AI</div>
""", unsafe_allow_html=True)

# -------------------------
# 1. UI INPUTS (cheap)
# -------------------------
col1, col2 = st.columns([3, 1])

with col1:
    st.subheader("📋 Input Information")
    with st.form("input_form", clear_on_submit=False):
        youtube_url = st.text_input(
            "🔗 Enter YouTube URL",
            placeholder="https://www.youtube.com/watch?v=...",
            help="Paste the full URL of the YouTube video"
        )
        query = st.text_input(
            "❓ Enter your question",
            placeholder="What is this video about?",
            help="Ask a specific question about the video content"
        )
        submitted = st.form_submit_button("🚀 Ask", use_container_width=True)

with col2:
    st.subheader("ℹ️ Tips")
    st.info(
        "✓ Paste full YouTube URL\n"
        "✓ Ask specific questions\n"
        "✓ English videos work best"
    )

# -------------------------
# 2. CONTROL LOGIC
# -------------------------
if submitted:
    if not youtube_url:
        st.error("❌ Please enter a YouTube URL")
    elif not query:
        st.error("❌ Please enter a question")
    else:
        st.session_state["run"] = True
        st.session_state["youtube_url"] = youtube_url
        st.session_state["query"] = query

# -------------------------
# 3. HEAVY PROCESSING
# -------------------------
if st.session_state.get("run"):
    try:
        # Create containers for progress visualization
        status_container = st.container()
        
        # Define progress step information with emojis
        steps_info = {
            1: "📹 Extracting video ID",
            2: "🔍 Analyzing your query",
            3: "💬 Generating greeting",
            4: "📝 Fetching video transcript",
            5: "✂️ Splitting text into chunks",
            6: "🗄️ Creating/Loading vector database",
            7: "🔎 Searching for relevant content",
            8: "🔗 Building context",
            9: "🤖 Generating AI response",
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        def progress_callback(step, message):
            """Update progress bar and status text"""
            progress = step / 9
            progress_bar.progress(progress)
            status_text.info(f"{steps_info.get(step, message)}")
        
        # Run pipeline with progress callback
        result = run_pipeline(
            st.session_state["youtube_url"],
            st.session_state["query"],
            progress_callback=progress_callback
        )
        
        # Mark completion
        progress_bar.progress(1.0)
        status_text.success("✅ Processing complete!")
        
        st.session_state["result"] = result
        st.session_state["run"] = False
    except Exception as e:
        st.error(f"❌ Error processing video: {str(e)}")
        st.session_state["run"] = False

# -------------------------
# 4. OUTPUT (cheap)
# -------------------------
if "result" in st.session_state:
    st.markdown("---")
    st.subheader("✨ Result")
    st.markdown(st.session_state["result"])
