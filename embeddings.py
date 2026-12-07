import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = Path("chroma")


def collection_name(filename):
    """Nom de collection valide pour Chroma, dérivé du nom du fichier."""
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(filename).stem)
    return f"doc_{stem}"[:100]


def get_store(collection):
    return Chroma(
        collection_name=collection,
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(model=MODEL),
    )


def add_rows(collection, rows, batch_size=32):
    """Ajoute des (filename, page, passage) dans Chroma, par lots."""
    store = get_store(collection)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        docs = [
            Document(
                page_content=text,
                metadata={"filename": fname, "page": page, "passage_id": start + i},
            )
            for i, (fname, page, text) in enumerate(batch)
        ]
        ids = [f"{collection}-{start + i}" for i in range(len(batch))]
        store.add_documents(docs, ids=ids)
        print(f"{min(start + batch_size, len(rows))}/{len(rows)} passages indexés")
    return len(rows)


def search(collection, question, k=4):
    return get_store(collection).similarity_search(question, k=k)


if __name__ == "__main__":
    import sys
    from ingest import extract_rows

    pdf, question = sys.argv[1], sys.argv[2]
    name = collection_name(pdf)
    if get_store(name)._collection.count() == 0:
        add_rows(name, extract_rows(pdf))
    for doc in search(name, question):
        print(doc.metadata["filename"], "page", doc.metadata["page"],
              "id", doc.metadata["passage_id"])
        print(doc.page_content[:250], "\n---")