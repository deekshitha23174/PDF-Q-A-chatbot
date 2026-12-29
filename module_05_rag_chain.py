
from dotenv import load_dotenv
import warnings
import os

# LLM
from langchain_groq import ChatGroq

# Prompt
from langchain_core.prompts import ChatPromptTemplate

# PDF Loading
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings and Vector Store
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# RAG Chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

warnings.filterwarnings("ignore")

load_dotenv()

# Step 1: Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

# Step 2: Create Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 3: Load PDF
pdf_path = "Vcube_Mysql_Queries.pdf"

loader = PyPDFLoader(pdf_path)
pages = loader.load()

print("Total pages:", len(pages))

# Step 4: Split PDF
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300
)

chunks = text_splitter.split_documents(pages)

print("Total chunks:", len(chunks))

# Step 5: Store in ChromaDB
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db_sqljoins",
    collection_name="sql_joins_collection"
)

print("PDF successfully stored in ChromaDB!")

# Step 6: Create Prompt
rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a PDF Question Answering Assistant.

Answer questions using ONLY the provided context.

RULES:
1. Answer directly and clearly.
2. Include only information relevant to the question.
3. Do not include unrelated table data or SQL queries.
4. Avoid unnecessary explanations.
5. Use bullet points for multiple items.
6. If the question asks for a count, provide the count
   and list the items.
7. Never invent information.
8. If the answer is unavailable, say:
   "I don't know based on the provided document."

CONTEXT:
{context}
"""
    ),
    ("human", "{input}")
])

# Step 7: Create Document Chain
documents_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=rag_prompt
)

# Step 8: Create Retriever
retrieval = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 5,
        "fetch_k": 10,
        "lambda_mult": 0.7
    }
)

# Step 9: Create RAG Chain
rag_chain = create_retrieval_chain(
    retrieval,
    documents_chain
)

# Step 10: Ask Questions
while True:

    question = input("\nAsk a question about your PDF (type exit to stop): ")

    if question.lower() == "exit":
        break

    response = rag_chain.invoke({
        "input": question
    })

    print("\nAI Answer:")
    print(response["answer"])
