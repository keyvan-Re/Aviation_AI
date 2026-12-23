"""Build the FAISS index using the same local embeddings as app.py.

Run from the repository root:
    python create_db.py

Place source PDF manuals in ./docs. The generated ./my_vector_db directory
must be deployed alongside app.py.
"""

from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
VECTOR_DB_DIR = BASE_DIR / "my_vector_db"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"PDF source folder not found: {DOCS_DIR}. Create ./docs and add PDF files."
        )

    print(f"Loading PDFs from {DOCS_DIR}...")
    loader = PyPDFDirectoryLoader(str(DOCS_DIR))
    documents = loader.load()

    if not documents:
        raise RuntimeError(f"No PDF pages were loaded from {DOCS_DIR}.")

    print(f"Loaded {len(documents)} pages in total.")
    print("Splitting text...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise RuntimeError("No text chunks were created from the PDF documents.")

    print(f"Created {len(chunks)} text chunks.")
    print(f"Loading local embedding model: {EMBEDDING_MODEL_NAME}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Creating FAISS vector database...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(VECTOR_DB_DIR))

    print(f"Done! Database saved to: {VECTOR_DB_DIR}")


if __name__ == "__main__":
    main()
