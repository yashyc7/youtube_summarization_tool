from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import os 

def get_or_create_chroma_store(video_id, chunks=None):
    persist_dir = f"chroma_db/{video_id}"

    embeddings = OllamaEmbeddings(
        model="all-minilm:latest"
    )

    # If DB exists → load
    if os.path.exists(persist_dir):
        return Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings
        )

    # Otherwise create
    if chunks is None:
        raise ValueError("Chunks required to create new vector store.")

    vector_store = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    vector_store.persist()
    return vector_store
