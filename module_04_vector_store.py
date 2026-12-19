import warnings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
warnings.filterwarnings("ignore")
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
pdf_path="Vcube_Mysql_Querys.pdf"

loader=PyPDFLoader(pdf_path)
pages=loader.load()
print(f"Total pages: {len(pages)}")
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False
)
chunks=text_splitter.split_documents(pages)
print(f"\n Total chunks created: {len(chunks)} from {len(pages)} original pages" )
embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#print(f"Sample embedding shape: {len(sample_embedding)}")
#print(f" first 5 values: {sample_embedding[:5]}")
sample_embedding=embeddings.embed_query("Hello, how are you?")
persist_directory="./chroma_db"
vector_store=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="pdf_collection"
)
print(f"Stored {len(chunks)} chunks in chromaDB!")
print(f"Data Saved to: {os.path.abspath(persist_directory)}")
     
query="what is attention machanism"
results=vector_store.similarity_search(query,k=3)
for doc in results:
    print(f"\n\n Document content: {doc.page_content[:500]}")
    print(f"\n Meta data of chunk :{doc.metadata}")
