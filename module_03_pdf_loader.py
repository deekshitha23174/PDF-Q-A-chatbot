from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import warnings
warnings.filterwarnings("ignore")
pdf_path="Vcube_Mysql_Querys.pdf"
loader=PyPDFLoader(pdf_path)
pages=loader.load()
print(f"Total pages: {len(pages)}")
#print(pages[0].page_content[:500])
#print(f"\n Meta data of page 1:{pages[0].metadata}")
total_characters=sum(len(page.page_content) for page in pages)
estimated_tokens=total_characters//4
print(f"\n Total characters present in pdf: {total_characters:,}")
print(f"So estimated tokens are: {estimated_tokens:,}")
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False
)
chunks=text_splitter.split_documents(pages)
print(f"\n Total chunks created: {len(chunks)}")
print({f"Total original pages: {len(pages)}"})
print(chunks[0].page_content[:500])
if len(chunks)>2:
    print(f"\n Meta data of chunk 1:{chunks[0].metadata}")

    
