from pathlib import Path

import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Lab", layout="wide")
st.title("RAG local : Ollama + LangChain")

# ---------- Indexation ----------
st.header("1. Choisir et indexer un PDF")
pdfs = sorted(p.name for p in Path(".").glob("*.pdf"))
if not pdfs:
    st.warning("Aucun PDF dans le dossier courant. Copie attention.pdf ici.")
choice = st.selectbox("Choose a local PDF", pdfs)

if st.button("Index PDF", disabled=not pdfs):
    with st.spinner("Extraction et indexation en cours..."):
        try:
            with open(choice, "rb") as f:
                r = requests.post(
                    f"{API}/index",
                    files={"file": (choice, f, "application/pdf")},
                    timeout=1800,
                )
            if r.ok:
                info = r.json()
                st.session_state["active"] = info
                st.success(f"Index actif : {info['filename']} ({info['passages']} passages)")
            else:
                st.error(f"Erreur {r.status_code} : {r.json().get('detail', r.text)}")
        except requests.RequestException as e:
            st.error(f"Backend injoignable : {e}")

if "active" in st.session_state:
    a = st.session_state["active"]
    st.info(f"Fichier actif : **{a['filename']}** ({a['passages']} passages)")

# ---------- Questions ----------
st.header("2. Poser une question")
question = st.text_input("Question", "Why does the decoder mask future positions?")
k = st.slider("Passages", 1, 8, 4)
output = st.radio("Sortie", ["Passages only", "Answer with sources"], horizontal=True)

if st.button("Run"):
    route = "retrieve" if output == "Passages only" else "ask"
    body = {"question": question, "mode": "dense", "k": k}
    with st.spinner("Calcul en cours (peut être lent sur CPU)..."):
        try:
            r = requests.post(f"{API}/{route}", json=body, timeout=600)
        except requests.RequestException as e:
            st.error(f"Backend injoignable : {e}")
            st.stop()
    if not r.ok:
        st.error(f"Erreur {r.status_code} : {r.json().get('detail', r.text)}")
        st.stop()

    data = r.json()
    if "answer" in data:
        st.subheader("Réponse")
        st.write(data["answer"])
    st.subheader("Preuves")
    for p in data["passages"]:
        with st.expander(f"[{p['source_id']}] {p['filename']} - page {p['page']}"):
            st.write(p["excerpt"])