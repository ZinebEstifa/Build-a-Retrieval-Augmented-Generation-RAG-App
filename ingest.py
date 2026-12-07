from pathlib import Path
from pypdf import PdfReader

WINDOW = 160   # mots par passage
OVERLAP = 32   # mots répétés depuis le passage précédent


def chunks(text, size=WINDOW, overlap=OVERLAP):
    """Découpe un texte en fenêtres de `size` mots, avec `overlap` mots de recouvrement."""
    words = text.split()
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def extract_rows(pdf_path):
    """Retourne une liste de (filename, page_physique, passage). Les pages commencent à 1."""
    reader = PdfReader(pdf_path)
    filename = Path(pdf_path).name
    rows = []
    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((filename, page_number, passage))
    return rows


if __name__ == "__main__":
    import sys
    rows = extract_rows(sys.argv[1])
    print(f"{len(rows)} passages")
    print(rows[0])