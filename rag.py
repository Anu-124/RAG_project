import os
import streamlit as st
import numpy as np
import faiss

from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai

# Load API key
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini
if API_KEY:
    client = genai.Client(api_key=API_KEY)
else:
    client = None

# Gemini model
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Streamlit page configuration
st.set_page_config(
    page_title="Basic RAG Application",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Basic RAG Application")
st.write("Ask questions using your documents or general knowledge.")

# Load embedding model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_embedding_model()

# Session state
if "index" not in st.session_state:
    st.session_state.index = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

# Text chunking function
def split_text(text, chunk_size=500, overlap=100):

    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])

        if chunk.strip():
            chunks.append(chunk)

    return chunks


# Extract text from uploaded documents
def extract_text(file):

    if file.name.endswith(".txt"):
        return file.getvalue().decode("utf-8", errors="ignore")

    elif file.name.endswith(".pdf"):

        pdf = PdfReader(BytesIO(file.getvalue()))

        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        return text

    return ""


# Create FAISS vector database
def create_vector_database(files):

    all_chunks = []

    for file in files:

        text = extract_text(file)

        chunks = split_text(text)

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": file.name
            })

    if not all_chunks:
        return None, []

    # Generate embeddings
    texts = [item["text"] for item in all_chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    # Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index, all_chunks


# Retrieve relevant chunks
def retrieve_context(query, top_k=4):

    if st.session_state.index is None:
        return []

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    # Avoid requesting more results than available chunks
    top_k = min(top_k, len(st.session_state.chunks))

    scores, indices = st.session_state.index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx != -1:
            results.append({
                "text": st.session_state.chunks[idx]["text"],
                "source": st.session_state.chunks[idx]["source"],
                "score": float(score)
            })

    return results


# Generate answer using Gemini
def generate_answer(query, context):

    if client is None:
        return "Please configure your GEMINI_API_KEY in the .env file."

    if context:

        context_text = ""

        for item in context:
            context_text += (
                f"\nSource: {item['source']}\n"
                f"{item['text']}\n"
            )

        prompt = f"""
You are a helpful AI assistant using a RAG system.

User Question:
{query}

Retrieved Document Context:
{context_text}

Instructions:
1. First check whether the context is relevant to the question.
2. If relevant, use it to answer accurately.
3. If the context is insufficient or irrelevant, answer
   using your general knowledge.
4. Never invent facts or pretend that information came
   from uploaded documents when it did not.
5. Give a clear and beginner-friendly answer.
6. Mention when you are using general knowledge instead
   of document information.
"""

    else:

        prompt = f"""
You are a helpful AI assistant.

Answer this user question using your general knowledge.

Question: {query}

Give an accurate, clear and beginner-friendly answer.
If you are unsure about something, say so.
"""

    try:

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        if response.text:
            return response.text

        return "Gemini returned an empty response. Please try again."

    except Exception as e:

        return f"Gemini API Error: {str(e)}"


# Sidebar
st.sidebar.header("📁 Knowledge Base")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT documents",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.sidebar.button("Process Documents"):

    if uploaded_files:

        with st.spinner("Creating knowledge base..."):

            try:
                index, chunks = create_vector_database(
                    uploaded_files
                )

                st.session_state.index = index
                st.session_state.chunks = chunks

                if index is not None:
                    st.sidebar.success(
                        f"Processed {len(chunks)} text chunks!"
                    )
                else:
                    st.sidebar.warning(
                        "No readable text found in documents."
                    )

            except Exception as e:
                st.sidebar.error(f"Document processing error: {e}")

    else:
        st.sidebar.warning("Upload documents first.")


# Main question input
st.subheader("💬 Ask Your Question")

query = st.text_input(
    "Enter your question:",
    placeholder="What is Machine Learning?"
)

if st.button("Get Answer"):

    if not query.strip():

        st.warning("Please enter a question.")

    elif client is None:

        st.error("Gemini API key is missing. Check your .env file.")

    else:

        with st.spinner("Searching and generating answer..."):

            try:
                # Step 1: Retrieval
                context = retrieve_context(query)

                # Step 2: Generation
                answer = generate_answer(query, context)

            except Exception as e:
                answer = f"Application Error: {str(e)}"
                context = []

        st.subheader("📝 Answer")
        st.write(answer)

        # Display retrieved sources
        if context:

            with st.expander("View Retrieved Sources"):

                for i, item in enumerate(context):

                    st.markdown(
                        f"**Source {i+1}: {item['source']}**"
                    )

                    st.write(item["text"])

                    st.caption(
                        f"Similarity Score: {item['score']:.4f}"
                    )

        else:

            st.info(
                "No document context available. "
                "Answer generated using general knowledge."
            )
