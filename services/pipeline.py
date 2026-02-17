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


def run_pipeline(url, query):  # returns the text
    # first step is to get the video id of the url
    video_id = extract_video_id(url)
    if video_id is not None:
        # first we must understand the query and basis on that return the answer
        # if the query is basic greeting find the query_embedding semantic meaning to determine this
        # then reply normally like hi my name is professional assitant etc etc how can i assist you today ?

        greeting = is_greeting(query)

        if greeting:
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

        if not greeting:
            # then what we will do is to get the transcriptions out of the video id using the library youtube transcript api
            transcripts_text = get_transcript(video_id)

            # step 1 first lets use the chunnker to divide the texts in smaller parts
            splitter_text = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
                separators=["\n\n", "\n", ". ", " ", ""],
            )

            chunks = splitter_text.split_text(transcripts_text)

            # step 2 get or create the chroma vector db
            vector_store = get_or_create_chroma_store(chunks=chunks, video_id=video_id)

            # step 3 reterivers  next is the reterival based upon query
            docs = vector_store.similarity_search(query=query, k=2)

            # step 4 build context
            context = "\n\n".join(doc.page_content for doc in docs)

            # step 5 prompt generation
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

    return "No video id is found Please open video then copy the link from the url"
