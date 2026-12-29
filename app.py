
import streamlit as st
from dotenv import load_dotenv
import tempfile
import os

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

# LOAD ENVIRONMENT VARIABLES
load_dotenv()

# PAGE CONFIGURATION
st.set_page_config(
    page_title="PDF Q&A Chatbot",
    layout="wide"
)

# SESSION STATE
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None

# LLM
@st.cache_resource
def get_llm():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it in Streamlit Secrets.")

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.2,
        groq_api_key=api_key
    )

# EMBEDDINGS
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

llm = get_llm()
embeddings = get_embeddings()

# RAG PROMPT
rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful PDF question-answering assistant.

Answer using ONLY the information in the provided PDF context.

Rules:
- Give clear and concise answers.
- Use bullet points when listing multiple items.
- Do not display the retrieved PDF text or chunks.
- Do not include unrelated information.
- If the answer is not available in the context, say:
"I don't know based on the provided document."

Context:
{context}"""
    ),
    ("human", "{input}")
])

# PDF PROCESSING FUNCTION
def process_pdf(upload_file):

    temp_file_path = None

    try:
        with st.spinner("Processing PDF..."):

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as temp_file:

                temp_file.write(upload_file.getvalue())
                temp_file_path = temp_file.name

            loader = PyPDFLoader(temp_file_path)
            pages = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = text_splitter.split_documents(pages)

            if not chunks:
                raise ValueError(
                    "No readable text found in this PDF."
                )

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                collection_name="streamlit_pdf"
            )

            return vector_store, len(pages), len(chunks)

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

# MAIN APPLICATION
st.title("PDF Q&A Chatbot")

st.caption(
    "Upload a PDF document and ask questions about it! "
    "Powered by Groq + LangChain + ChromaDB"
)

# SIDEBAR
with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Upload your PDF here",
        type=["pdf"]
    )

    if uploaded_file:

        if uploaded_file.name != st.session_state.uploaded_filename:

            try:
                vector_store, num_pages, num_chunks = process_pdf(
                    uploaded_file
                )

                st.session_state.vector_store = vector_store
                st.session_state.pdf_processed = True
                st.session_state.uploaded_filename = uploaded_file.name
                st.session_state.chat_history = []

                st.success(
                    f"PDF processed successfully: {num_pages} pages."
                )

            except Exception as e:
                st.error(f"Error processing PDF: {e}")

    if st.session_state.pdf_processed:

        st.success("PDF is ready for questions!")

        if st.button("Upload New PDF"):

            st.session_state.pdf_processed = False
            st.session_state.vector_store = None
            st.session_state.uploaded_filename = None
            st.session_state.chat_history = []

            st.rerun()

    st.divider()

    st.markdown("""
    ### How it works

    1. Upload a PDF document.
    2. The PDF is split into chunks.
    3. Text is converted into embeddings.
    4. Ask questions about the PDF.
    5. AI generates answers using the PDF.

    **RAG:** Retrieval Augmented Generation
    """)

# DISPLAY CHAT HISTORY
for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# CHAT INPUT
user_question = st.chat_input(
    "Ask a question about the PDF...",
    disabled=not st.session_state.pdf_processed
)

# QUESTION ANSWERING
if user_question:

    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):

        try:
            with st.spinner("Searching PDF and generating answer..."):

                document_chain = create_stuff_documents_chain(
                    llm=llm,
                    prompt=rag_prompt
                )

                retrieval = st.session_state.vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                )

                rag_chain = create_retrieval_chain(
                    retrieval,
                    document_chain
                )

                response = rag_chain.invoke({
                    "input": user_question
                })

                answer = response["answer"]

            # DISPLAY ONLY THE AI ANSWER
            st.markdown(answer)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(f"Error generating answer: {e}")

# INITIAL MESSAGE
if not st.session_state.pdf_processed:
    st.info("Upload a PDF to start asking questions!")
