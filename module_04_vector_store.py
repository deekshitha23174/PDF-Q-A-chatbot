
import warnings
import os

warnings.filterwarnings("ignore")

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Step 1: Load PDF
pdf_path = "Vcube_Mysql_Queries.pdf"

loader = PyPDFLoader(pdf_path)
pages = loader.load()

print(f"Total pages: {len(pages)}")

# Step 2: Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False
)

chunks = text_splitter.split_documents(pages)

print(f"Total chunks created: {len(chunks)}")

# Step 3: Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

sample_embedding = embeddings.embed_query(
    "What are SQL joins?"
)

print(f"Embedding size: {len(sample_embedding)}")

# Step 4: Create vector database
persist_directory = "./chroma_db_sqljoins"

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="sql_joins_collection"
)

print(f"Stored {len(chunks)} chunks in ChromaDB!")

print(f"Data saved to: {os.path.abspath(persist_directory)}")

# Step 5: Test similarity search
query = "How many types of SQL joins are there?"

results = vector_store.similarity_search(
    query,
    k=6
)

# Step 6: Display retrieved results
for i, doc in enumerate(results):

    print(f"\nDocument {i+1}")

    print(f"Content: {doc.page_content}")

    print(f"Metadata: {doc.metadata}")
