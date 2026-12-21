from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from langchain_core.documents import Document


#Extract Data From the PDF File
def load_pdf_file(data):
    loader= DirectoryLoader(data,
                            glob="*.pdf",
                            loader_cls=PyPDFLoader)

    documents=loader.load()

    return documents



def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Given a list of Document objects, return a new list of Document objects
    containing only 'source' in metadata and the original page_content.
    """
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src}
            )
        )
    return minimal_docs



#Split the Data into Text Chunks
def text_split(extracted_data):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    text_chunks=text_splitter.split_documents(extracted_data)
    return text_chunks



from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

#Download the Embeddings from Google Gemini via API
class Dim768Embeddings(GoogleGenerativeAIEmbeddings):
    """embedding-001 returns 3072 dims by default; the Pinecone index is 768,
    so pin the dimension on every call (the constructor value is not applied
    to embed_documents/embed_query by langchain-google-genai)."""

    def embed_documents(self, texts, **kwargs):
        kwargs.setdefault("output_dimensionality", 768)
        return super().embed_documents(texts, **kwargs)

    def embed_query(self, text, **kwargs):
        kwargs.setdefault("output_dimensionality", 768)
        return super().embed_query(text, **kwargs)


def get_google_embeddings():
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    if not google_api_key:
        raise ValueError("GOOGLE_API_KEY is not set in the environment variables.")

    model = os.environ.get("GEMINI_EMBED_MODEL", "models/gemini-embedding-001").strip()
    embeddings = Dim768Embeddings(
        model=model,
        google_api_key=google_api_key,
        transport="rest"
    )
    return embeddings
