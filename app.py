
import streamlit as st
from dotenv import load_dotenv
import tempfile
import os

# LLM
from langchain_groq import ChatGroq

# Prompt
from langchain_core.prompts import ChatPromptTemplate

# PDF Loading & Chunking
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings & Vector Store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# RAG Chain Builders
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


# LLM
@st.cache_resource
def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.7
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
        """You are a helpful assistant that answers questions based ONLY
on the provided context from a PDF document.

RULES:
- Answer the question using ONLY the information in the context below.
- Be concise and direct in your response.
- If the context contains relevant information, provide a clear answer.
- Use bullet points for listing multiple items.

IMPORTANT:
If the answer is NOT in the provided context, strictly say:
"I don't know based on the provided document."

Do NOT make up or assume any information.

CONTEXT:
{context}"""
    ),
    (
        "human",
        "{input}"
    )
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

        # LOAD PDF
        with st.spinner("Loading PDF..."):

            loader = PyPDFLoader(temp_file_path)

            pages = loader.load()

        # SPLIT PDF INTO CHUNKS
        with st.spinner("Splitting into chunks..."):

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = text_splitter.split_documents(pages)

        if not chunks:
            raise ValueError(
                "No readable text found in the PDF."
            )

        # DEBUG: CHECK CHUNKS
        print("Total pages:", len(pages))
        print("Total chunks:", len(chunks))

        for i, chunk in enumerate(chunks):
            print(f"Chunk {i+1}:")
            print(chunk.page_content[:300])

        # CREATE VECTOR STORE
        with st.spinner(
            f"Creating embeddings for {len(chunks)} chunks..."
        ):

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
    "Upload a PDF file and ask questions about it! "
    "Powered by Groq + LangChain + ChromaDB"
)


# SIDEBAR
with st.sidebar:

    st.header("Upload PDF")

    uploaded_file = st.file_uploader(
        "Drag and drop your PDF here",
        type=["pdf"],
        help="Upload your PDF file to start asking questions."
    )

    # PROCESS PDF
    if uploaded_file and not st.session_state.pdf_processed:

        try:

            vector_store, num_pages, num_chunks = process_pdf(
                uploaded_file
            )

            st.session_state.vector_store = vector_store

            st.session_state.pdf_processed = True

            st.session_state.chat_history = []

            st.success(
                f"Processed: {num_pages} pages -> {num_chunks} chunks"
            )

        except Exception as e:

            st.error(f"Error processing PDF: {e}")

    # PDF STATUS
    if st.session_state.pdf_processed:

        st.success(
            "PDF processed successfully! "
            "Now you can ask questions about it."
        )

        if st.button("Upload New PDF"):

            st.session_state.pdf_processed = False

            st.session_state.vector_store = None

            st.session_state.chat_history = []

            st.rerun()

    st.divider()

    # HOW IT WORKS
    st.markdown("""
### How it works

1. **Upload** a PDF document
2. The app **splits** it into small chunks
3. Chunks are converted to **embeddings**
4. Ask a question → app **searches** for relevant chunks
5. Relevant chunks + question → **LLM** → Answer!

_This is called **RAG** (Retrieval Augmented Generation)_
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

    # USER MESSAGE
    with st.chat_message("user"):

        st.markdown(user_question)

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

    # ASSISTANT MESSAGE
    with st.chat_message("assistant"):

        with st.spinner("Searching PDF and generating answer..."):

            # DOCUMENT CHAIN
            document_chain = create_stuff_documents_chain(
                llm,
                rag_prompt
            )

            # RETRIEVER
            retrieval = st.session_state.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )

            # RAG CHAIN
            rag_chain = create_retrieval_chain(
                retrieval,
                document_chain
            )

            # GET RESPONSE
            response = rag_chain.invoke({
                "input": user_question
            })

            answer = response["answer"]

        # DISPLAY RETRIEVED CONTEXT
        st.subheader("Retrieved PDF Content")

        for i, doc in enumerate(response["context"], 1):

            page_num = doc.metadata.get("page", "?")

            st.markdown(
                f"**Chunk {i} (Page {page_num})**"
            )

            st.write(doc.page_content)

            st.divider()

        # DISPLAY AI ANSWER
        st.subheader("AI Answer")

        st.markdown(answer)

        # SOURCE CHUNKS
        with st.expander("View Source Chunks"):

            for i, doc in enumerate(response["context"], 1):

                page_num = doc.metadata.get("page", "?")

                st.markdown(
                    f"**Chunk {i} (Page {page_num})**"
                )

                st.caption(
                    doc.page_content[:300] + "..."
                )

                st.divider()

    # SAVE ASSISTANT RESPONSE
    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer
    })


# INITIAL MESSAGE
if not st.session_state.pdf_processed:

    st.info("Upload a PDF to start asking questions!")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("## 1. Upload PDF")

        st.markdown(
            "Drag a PDF file into the sidebar uploader."
        )

    with col2:

        st.markdown("## 2. Ask Questions")

        st.markdown(
            "Once the PDF is processed, ask questions in the chat input."
        )

    with col3:

        st.markdown("## 3. Get Answers")

        st.markdown(
            "The app will search the PDF and provide answers based on its content."
        )
