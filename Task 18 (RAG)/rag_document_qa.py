
import os
import json
import hashlib
import re
from pathlib import Path

import faiss
import numpy as np

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv


# =====================================================
# 1. CONFIGURATION
# =====================================================

# Sirf yahan document ka naam change karna hai.
DOCUMENT_PATH = "Project Report.pdf"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Gemini model
LLM_MODEL = "gemini-3.5-flash-lite"

# Chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Retrieval settings
TOP_K = 5

# Vector database directory
VECTOR_DIR = Path("vector_store")
INDEX_PATH = VECTOR_DIR / "index.faiss"
CHUNKS_PATH = VECTOR_DIR / "chunks.json"
INFO_PATH = VECTOR_DIR / "index_info.json"


# =====================================================
# 2. ENVIRONMENT SETUP
# =====================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY missing. Please add it to your .env file."
    )

client = genai.Client(api_key=API_KEY)


# =====================================================
# 3. DOCUMENT LOADING
# =====================================================

def load_document(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            "This version supports PDF documents only."
        )

    print("\nLoading PDF document...")

    reader = PdfReader(str(path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        text = re.sub(r"\s+", " ", text).strip()

        if text:
            pages.append({
                "text": text,
                "page": page_number
            })

    if not pages:
        raise ValueError(
            "No extractable text found. "
            "This PDF may be scanned and require OCR."
        )

    print(f"Total PDF pages: {len(reader.pages)}")
    print(f"Pages containing text: {len(pages)}")

    return pages


# =====================================================
# 4. TEXT CHUNKING
# =====================================================

def split_text(text, chunk_size, overlap):

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            # Try to split at a sentence or word boundary
            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("? ", start, end),
                text.rfind("! ", start, end),
                text.rfind(" ", start, end)
            )

            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - overlap, start + 1)

    return chunks


def create_chunks(pages):

    print("\nCreating document chunks...")

    all_chunks = []

    for page_data in pages:

        page_text = page_data["text"]

        page_chunks = split_text(
            page_text,
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for chunk_number, chunk_text in enumerate(
            page_chunks, start=1
        ):

            all_chunks.append({
                "text": chunk_text,
                "page": page_data["page"],
                "chunk_number": chunk_number
            })

    print(f"Total chunks created: {len(all_chunks)}")

    return all_chunks


# =====================================================
# 5. DOCUMENT FINGERPRINT
# =====================================================

def get_document_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


# =====================================================
# 6. LOAD EMBEDDING MODEL
# =====================================================

def load_embedding_model():

    print("\nLoading embedding model...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Embedding model loaded.")

    return model


# =====================================================
# 7. GENERATE EMBEDDINGS
# =====================================================

def generate_embeddings(chunks, model):

    print("\nGenerating embeddings...")

    texts = [item["text"] for item in chunks]

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    print("Embeddings generated successfully.")
    print("Embedding shape:", embeddings.shape)

    return embeddings


# =====================================================
# 8. BUILD FAISS VECTOR DATABASE
# =====================================================

def build_vector_database(chunks, embeddings):

    print("\nBuilding FAISS vector database...")

    dimension = embeddings.shape[1]

    # Inner product on normalized vectors = cosine similarity
    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    VECTOR_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(INDEX_PATH)
    )

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("FAISS database saved successfully.")

    return index


# =====================================================
# 9. SAVE INDEX INFORMATION
# =====================================================

def save_index_info(file_path, document_hash):

    info = {
        "document_path": str(Path(file_path).resolve()),
        "document_hash": document_hash,
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP
    }

    with open(INFO_PATH, "w", encoding="utf-8") as file:

        json.dump(info, file, indent=4)


# =====================================================
# 10. LOAD OR REBUILD VECTOR DATABASE
# =====================================================

def prepare_vector_database(file_path, model):

    document_hash = get_document_hash(file_path)

    if (
        INDEX_PATH.exists()
        and CHUNKS_PATH.exists()
        and INFO_PATH.exists()
    ):

        with open(INFO_PATH, "r", encoding="utf-8") as file:
            saved_info = json.load(file)

        same_document = (
            saved_info.get("document_hash") == document_hash
            and saved_info.get("document_path")
            == str(Path(file_path).resolve())
            and saved_info.get("embedding_model")
            == EMBEDDING_MODEL
            and saved_info.get("chunk_size") == CHUNK_SIZE
            and saved_info.get("chunk_overlap") == CHUNK_OVERLAP
        )

        if same_document:

            print("\nExisting vector database found.")

            index = faiss.read_index(str(INDEX_PATH))

            with open(
                CHUNKS_PATH, "r", encoding="utf-8"
            ) as file:

                chunks = json.load(file)

            if index.ntotal == len(chunks) and index.ntotal > 0:
                print("Using existing vector database.")
                return index, chunks

            print("Index mismatch. Rebuilding database.")

    print("\nNew or changed document detected.")

    pages = load_document(file_path)

    chunks = create_chunks(pages)

    if not chunks:
        raise ValueError("No chunks were generated.")

    embeddings = generate_embeddings(chunks, model)

    index = build_vector_database(
        chunks,
        embeddings
    )

    save_index_info(file_path, document_hash)

    print("\nVector database ready.")

    return index, chunks


# =====================================================
# 11. QUESTION EMBEDDING AND RETRIEVAL
# =====================================================

def retrieve_relevant_chunks(
    question,
    model,
    index,
    chunks
):

    print("\nSearching relevant document information...")

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    k = min(TOP_K, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        k
    )

    retrieved = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        item = chunks[int(idx)].copy()

        item["similarity_score"] = float(score)

        retrieved.append(item)

    return retrieved


# =====================================================
# 12. GENERATE ANSWER USING GEMINI
# =====================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:

        return (
            "The answer could not be found in the "
            "provided document."
        )

    context_parts = []

    for item in retrieved_chunks:

        context_parts.append(
            f"""
            [Page {item['page']}]

            {item['text']}
            """
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are a document-based Question Answering Assistant.

Your task is to answer the user's question using
ONLY the provided document context.

STRICT RULES:

1. Use only information present in the context.
2. Do not invent facts or unsupported details.
3. If the answer is not available in the context,
   clearly say that the information was not found
   in the provided document.
4. Write clear and understandable answers.
5. Answer according to the user's question.
6. Include page references such as [Page 3]
   wherever possible.
7. If the context only partially answers the question,
   explain what information is available and what
   is missing.
8. Do not confuse similar technical terms.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

FINAL ANSWER:
"""

    print("\nGenerating answer...")

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:
        return "The model returned an empty response."

    return answer.strip()


# =====================================================
# 13. COMPLETE RAG PIPELINE
# =====================================================

def initialize_rag():

    print("=" * 60)
    print("REUSABLE DOCUMENT RAG SYSTEM")
    print("=" * 60)

    if not Path(DOCUMENT_PATH).exists():
        raise FileNotFoundError(
            f"Please place your PDF in this folder: "
            f"{DOCUMENT_PATH}"
        )

    model = load_embedding_model()

    index, chunks = prepare_vector_database(
        DOCUMENT_PATH,
        model
    )

    print("\nRAG system initialized successfully.")

    return model, index, chunks


# =====================================================
# 14. QUESTION ANSWERING
# =====================================================

def ask_question(question, model, index, chunks):

    if not question.strip():
        return

    retrieved = retrieve_relevant_chunks(
        question,
        model,
        index,
        chunks
    )

    if not retrieved:
        print("\nNo relevant information retrieved.")
        return

    answer = generate_answer(
        question,
        retrieved
    )

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)

    print(answer)

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for item in retrieved:

        print(
            f"Page: {item['page']} | "
            f"Similarity: {item['similarity_score']:.4f}"
        )


# =====================================================
# 15. MAIN CHAT INTERFACE
# =====================================================

def main():

    try:

        model, index, chunks = initialize_rag()

        print("\nYou can now ask questions about your PDF.")

        print("Type 'exit' to stop the system.")

        while True:

            print("\n" + "-" * 60)

            question = input("Enter your question: ").strip()

            if question.lower() in ["exit", "quit", "stop"]:
                print("\nRAG system closed.")
                break

            if not question:
                print("Please enter a valid question.")
                continue

            ask_question(
                question,
                model,
                index,
                chunks
            )

    except Exception as error:

        print("\nERROR:", str(error))


# =====================================================
# 16. PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
