from services.vid_extract import extract_video_id
from services.load_transcripts import get_transcript
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from services.store import get_or_create_chroma_store
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import OllamaEmbeddings
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDING_MODEL = OllamaEmbeddings(model="all-minilm:latest")
CHAT_MODEL = ChatOllama(model="qwen2.5:3b-instruct-q4_K_M", temperature=0)


GREETING_PROTOTYPES = [
    "hello",
    "hi",
    "hey",
    "good morning",
    "good evening",
    "how are you",
    "what's up",
    "greetings",
]

prototype_embeddings = EMBEDDING_MODEL.embed_documents(GREETING_PROTOTYPES)


def is_greeting(query: str, threshold: float = 0.75) -> bool:
    if not query:
        return False

    query_embedding = EMBEDDING_MODEL.embed_query(query)

    # sklearn expects 2D arrays
    similarities = cosine_similarity([query_embedding], prototype_embeddings)[0]

    return np.max(similarities) >= threshold


def run_pipeline(url, query, progress_callback=None):  # returns the text
    def update_status(step, message):
        """Helper to call progress callback if provided"""
        if progress_callback:
            progress_callback(step, message)
    
    # Step 1: Extract video ID
    update_status(1, "Extracting video ID...")
    video_id = extract_video_id(url)
    
    if video_id is None:
        return "No video id is found Please open video then copy the link from the url"
    
    # Step 2: Check if greeting
    update_status(2, "Analyzing query...")
    greeting = is_greeting(query)
    
    if greeting:
        update_status(3, "Generating greeting response...")
        greeting_prompt = ChatPromptTemplate.from_template("""
        You are a friendly, professional YouTube video summarizer .

        The user has greeted you with:
        "{query}"

        Respond naturally and politely.
        Briefly introduce yourself and ask how you can help with the video.
        Keep the response short and conversational.
        """)
        greeting_chain = greeting_prompt | CHAT_MODEL | StrOutputParser()
        return greeting_chain.invoke({"query": query})
    
    # Step 3: Get transcript
    update_status(4, "Fetching video transcript...")
    transcripts_text = get_transcript(video_id)

    if transcripts_text in "please use the english video for getting summarisation".lower():
        return "please use the english video for getting summarisation"
    
    # Step 4: Split text into chunks
    update_status(5, "Splitting transcript into chunks...")
    splitter_text = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter_text.split_text(transcripts_text)
    
    # Step 5: Create or load vector store
    update_status(6, "Creating/Loading vector database...")
    vector_store = get_or_create_chroma_store(chunks=chunks, video_id=video_id)
    
    # Step 6: Search for similar documents
    update_status(7, "Searching for relevant content...")
    docs = vector_store.similarity_search(query=query, k=2)
    
    # Step 7: Build context
    update_status(8, "Building context...")
    context = "\n\n".join(doc.page_content for doc in docs)
    
    # Step 8: Generate answer
    update_status(9, "Generating AI response...")
    prompt_template = ChatPromptTemplate.from_template("""
    You are a professional YouTube video analysis assistant.

    Context (from video transcript):
    {context}

    User Question:
    {question}

    Rules:
    - Answer strictly using the transcript context.
    - Do not hallucinate.
    - If insufficient information exists, clearly say so.
    - Keep the response structured and concise.
    - Use bullet points where helpful.

    Answer:
    """)
    
    rag_chain = prompt_template | CHAT_MODEL | StrOutputParser()
    answer = rag_chain.invoke({"context": context, "question": query})
    
    return answer
