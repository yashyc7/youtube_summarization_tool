# YouTube RAG Summarizer

Paste a YouTube link, ask a question, and get an answer based on what is said in the video. The app takes the video transcript, stores it in a vector database, finds the most relevant parts for your question, and uses a local LLM to answer **only from the transcript**.

It runs fully **locally** with [Ollama](https://ollama.com/), [ChromaDB](https://www.trychroma.com/) and [Streamlit](https://streamlit.io/). No API key is needed.

## How it works

```
YouTube URL -> video ID -> transcript -> chunks -> embeddings in ChromaDB
                                                        |
        answer  <-  LLM (qwen2.5)  <-  top 2 chunks  <-  your question
```

1. **Extract video ID** from the `?v=` part of the URL (`services/vid_extract.py`).
2. **Greeting check**: if your message is like "hi" or "hello" (embedding similarity above 0.75 with greeting examples), a short friendly reply is given and the transcript is not fetched.
3. **Fetch transcript** in English using `youtube-transcript-api` (`services/load_transcripts.py`).
4. **Split** the text into chunks of 1000 characters with 150 overlap.
5. **Store**: embeddings are made with `all-minilm` and saved in `chroma_db/<video_id>/`. If the same video is used again, the saved database is loaded and nothing is re-embedded (`services/store.py`).
6. **Retrieve** the 2 chunks most similar to your question.
7. **Answer** with `qwen2.5:3b-instruct-q4_K_M` (temperature 0), told to use only the transcript and to say clearly if the information is not there.

The Streamlit UI shows a 9-step progress bar while this runs.

## Project structure

```
main.py                         Streamlit UI (inputs, progress bar, result)
services/
  pipeline.py                   Main flow: run_pipeline(url, query)
  vid_extract.py                Gets video ID from the URL
  load_transcripts.py           Fetches English transcript
  store.py                      Creates or loads the Chroma store per video
general_testing_of_library.py   Small script to test youtube-transcript-api
chroma_db/                      Saved vector stores, one folder per video
```

## Setup

### Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

### Steps

1. Pull the models:
   ```bash
   ollama pull all-minilm
   ollama pull qwen2.5:3b-instruct-q4_K_M
   ```
2. Clone the repo and install packages:
   ```bash
   git clone https://github.com/yashyc7/youtube_summarization_tool.git
   cd youtube_summarization_tool
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install streamlit youtube-transcript-api langchain langchain-classic langchain-core langchain-ollama langchain-chroma chromadb scikit-learn numpy
   ```
3. Start the app:
   ```bash
   streamlit run main.py
   ```
4. Open `http://localhost:8501`, paste a full YouTube URL such as `https://www.youtube.com/watch?v=...`, type your question, and click **Ask**.

## Tips

- Use the full `youtube.com/watch?v=...` link. Short `youtu.be` links are not supported yet.
- Only videos with **English** captions work.
- Ask specific questions for better answers, for example "What are the three main points?" instead of "Tell me everything".

## Tech stack

Python, Streamlit, LangChain, Ollama (`qwen2.5` and `all-minilm`), ChromaDB, youtube-transcript-api, scikit-learn

## Known limitations / ideas for next steps

- Only 2 chunks are retrieved, so long answers may miss details. Increase `k` in `pipeline.py` for broader answers.
- `youtu.be` links and non-English videos are not handled.
- The transcript is joined without spaces between snippets, which can slightly affect chunk quality.
