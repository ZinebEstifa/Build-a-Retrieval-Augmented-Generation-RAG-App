import sqlite3
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_ollama import ChatOllama
from pydantic import BaseModel
from pypdf import PdfReader

from embeddings import add_rows, collection_name, get_store
from ingest import extract_rows

CHAT_MODEL = "qwen3.5:2b"
MAX_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
MAX_PASSAGES = 3000
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="RAG Lab")


# ---------- SQLite : collection active ----------
def db():
    con = sqlite3.connect("index.db")
    con.execute("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT)")
    return con


def set_active(collection, filename, passages):
    with db() as con:
        con.execute("REPLACE INTO state VALUES ('collection', ?)", (collection,))
        con.execute("REPLACE INTO state VALUES ('filename', ?)", (filename,))
        con.execute("REPLACE INTO state VALUES ('passages', ?)", (str(passages),))


def get_active():
    with db() as con:
        rows = dict(con.execute("SELECT key, value FROM state").fetchall())
    if "collection" not in rows:
        raise HTTPException(503, "Aucun index actif : indexe d'abord un PDF avec /index.")
    return rows


# ---------- Modèles de requête ----------
class Query(BaseModel):
    question: str
    mode: str = "dense"
    k: int = 4


# ---------- Recherche ----------
def retrieve_passages(q: Query):
    active = get_active()
    try:
        docs = get_store(active["collection"]).similarity_search(q.question, k=q.k)
    except Exception as e:
        raise HTTPException(503, f"Recherche impossible (Ollama lancé ?) : {e}")
    return [
        {
            "source_id": d.metadata["passage_id"],
            "filename": d.metadata["filename"],
            "page": d.metadata["page"],
            "excerpt": d.page_content,
        }
        for d in docs
    ]


# ---------- Routes ----------
@app.post("/index")
async def index_pdf(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop gros (max 25 MiB).")
    name = Path(file.filename).name
    path = UPLOAD_DIR / name
    path.write_bytes(data)

    try:
        if len(PdfReader(path).pages) > MAX_PAGES:
            raise HTTPException(413, "Trop de pages (max 500).")
        rows = extract_rows(path)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"PDF illisible : {e}")
    if not rows:
        raise HTTPException(400, "Aucun texte extrait (PDF scanné ? il faudrait de l'OCR).")
    if len(rows) > MAX_PASSAGES:
        raise HTTPException(413, "Trop de passages (max 3000).")

    collection = collection_name(name)
    try:
        if get_store(collection)._collection.count() == 0:
            add_rows(collection, rows)
    except Exception as e:
        raise HTTPException(503, f"Indexation impossible (Ollama lancé ?) : {e}")

    set_active(collection, name, len(rows))
    return {"filename": name, "passages": len(rows), "collection": collection}


@app.post("/retrieve")
def retrieve(q: Query):
    return {"passages": retrieve_passages(q)}


@app.post("/ask")
def ask(q: Query):
    passages = retrieve_passages(q)
    context = "\n\n".join(
        f"[{p['source_id']}] ({p['filename']}, page {p['page']})\n{p['excerpt']}"
        for p in passages
    )
    prompt = (
        "Réponds à la question en utilisant UNIQUEMENT les extraits ci-dessous. "
        "Cite chaque affirmation avec l'identifiant de l'extrait entre crochets, par exemple [12]. "
        "Si les extraits ne permettent pas de répondre, réponds exactement : "
        "\"Les extraits ne contiennent pas assez d'informations pour répondre.\" "
        "N'invente rien.\n\n"
        f"EXTRAITS :\n{context}\n\nQUESTION : {q.question}\n\nRÉPONSE :"
    )
    try:
        answer = ChatOllama(model=CHAT_MODEL, temperature=0).invoke(prompt).content
    except Exception as e:
        raise HTTPException(503, f"Génération impossible (Ollama lancé ?) : {e}")
    return {"answer": answer, "passages": passages}