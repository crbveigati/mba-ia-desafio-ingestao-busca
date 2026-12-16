import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from providers import get_embeddings

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "document.pdf")
DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = os.getenv("PG_VECTOR_COLLECTION_NAME", "documentos_pdf")


def ingest_pdf():
    for var in ("DATABASE_URL",):
        if not os.getenv(var):
            raise RuntimeError(f"Variavel de ambiente {var} nao definida no .env")

    docs = PyPDFLoader(PDF_PATH).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150, add_start_index=False)
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise RuntimeError(f"Nenhum texto extraido de {PDF_PATH}")

    enriched = [
        Document(
            page_content=d.page_content,
            metadata={k: v for k, v in d.metadata.items() if v not in ("", None)},
        )
        for d in chunks
    ]
    ids = [f"doc-{i}" for i in range(len(enriched))]

    store = PGVector(
        embeddings=get_embeddings(),
        collection_name=COLLECTION_NAME,
        connection=DATABASE_URL,
        use_jsonb=True,
    )
    store.add_documents(documents=enriched, ids=ids)
    print(f"Ingestao concluida: {len(enriched)} chunks de {len(docs)} paginas na collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    ingest_pdf()
