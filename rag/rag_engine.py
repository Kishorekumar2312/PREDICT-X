"""Retrieval-Augmented Generation (RAG) Engine for Uploaded Maintenance Manuals."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import (
    EMBEDDING_MODEL_NAME,
    GEMINI_API_KEY,
    MANUALS_DIR,
    OPENAI_API_KEY,
    RAG_SIMILARITY_THRESHOLD,
    VECTORSTORE_DIR,
    setup_logging,
)

logger = setup_logging("predictx.rag_engine")

NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded manuals."


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from PDF, DOCX, or TXT manual files."""
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8", errors="ignore")
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages)
    if suffix == ".docx":
        doc = DocxDocument(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs)
    raise ValueError(f"Unsupported manual file type: {suffix}. Allowed: .pdf, .docx, .txt")


def chunk_text(text: str, chunk_size: int = 550, chunk_overlap: int = 90) -> List[str]:
    """Split text into overlapping chunks using LangChain splitter with clean fallback."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        return [c.strip() for c in splitter.split_text(cleaned) if c.strip()]
    except Exception:
        chunks: List[str] = []
        start = 0
        while start < len(cleaned):
            end = min(len(cleaned), start + chunk_size)
            chunks.append(cleaned[start:end].strip())
            if end == len(cleaned):
                break
            start = max(0, end - chunk_overlap)
        return [c for c in chunks if c]


class ManualRAGEngine:
    """Grounded RAG assistant answering strictly from uploaded PDF/DOCX/TXT manuals."""

    def __init__(self, manuals_dir: Path = MANUALS_DIR, index_dir: Path = VECTORSTORE_DIR) -> None:
        self.manuals_dir = manuals_dir
        self.index_dir = index_dir
        self.manuals_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.chunks: List[Dict[str, Any]] = []
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Any = None
        self.faiss_index: Any = None
        self.embedder: Any = None
        self._load_persisted_chunks()

    def _chunks_file(self) -> Path:
        return self.index_dir / "chunks.json"

    def _load_persisted_chunks(self) -> None:
        if self._chunks_file().exists():
            try:
                self.chunks = json.loads(self._chunks_file().read_text(encoding="utf-8"))
                self._rebuild_indices()
            except Exception as exc:
                logger.warning("Failed to load persisted RAG chunks: %s", exc)
                self.chunks = []

    def _save_chunks(self) -> None:
        self._chunks_file().write_text(json.dumps(self.chunks, indent=2), encoding="utf-8")

    def _try_load_embedder(self) -> Any:
        if self.embedder is not None:
            return self.embedder
        try:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=False)
            return self.embedder
        except Exception as exc:
            logger.info("SentenceTransformer unavailable (%s); using TF-IDF retrieval.", exc)
            return None

    def _rebuild_indices(self) -> None:
        if not self.chunks:
            self.tfidf_vectorizer = None
            self.tfidf_matrix = None
            self.faiss_index = None
            return

        texts = [c["text"] for c in self.chunks]
        self.tfidf_vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)

        # Build FAISS dense vector index if sentence-transformers & faiss are available
        try:
            import faiss

            embedder = self._try_load_embedder()
            if embedder is not None:
                embeddings = embedder.encode(texts, normalize_embeddings=True)
                embeddings = np.asarray(embeddings, dtype=np.float32)
                index = faiss.IndexFlatIP(embeddings.shape[1])
                index.add(embeddings)
                self.faiss_index = index
        except Exception as exc:
            logger.info("FAISS dense index skipped (%s); TF-IDF index active.", exc)
            self.faiss_index = None

    def ingest_file(self, file_path: Path) -> int:
        """Parse, chunk, and index a single uploaded manual file."""
        text = extract_text_from_file(file_path)
        doc_chunks = chunk_text(text)
        filename = file_path.name

        # Replace existing chunks for the same filename so re-uploads stay clean
        self.chunks = [c for c in self.chunks if c["source"] != filename]
        for idx, chunk in enumerate(doc_chunks):
            self.chunks.append({"source": filename, "chunk_id": idx + 1, "text": chunk})

        self._save_chunks()
        self._rebuild_indices()
        logger.info("Indexed manual '%s' (%d chunks).", filename, len(doc_chunks))
        return len(doc_chunks)

    def ingest_directory(self) -> Dict[str, int]:
        """Index all supported manuals in manuals_dir."""
        results: Dict[str, int] = {}
        for ext in ("*.pdf", "*.docx", "*.txt"):
            for path in sorted(self.manuals_dir.glob(ext)):
                results[path.name] = self.ingest_file(path)
        return results

    def clear_index(self) -> None:
        """Clear all indexed manual chunks (useful in isolated tests)."""
        self.chunks = []
        self.tfidf_vectorizer = None
        self.tfidf_matrix = None
        self.faiss_index = None
        if self._chunks_file().exists():
            self._chunks_file().unlink()

    def list_manuals(self) -> List[str]:
        """Return unique filenames currently indexed."""
        return sorted({c["source"] for c in self.chunks})

    def retrieve(self, question: str, top_k: int = 4) -> List[Tuple[Dict[str, Any], float]]:
        """Retrieve top_k relevant chunks with hybrid TF-IDF + FAISS cosine scores."""
        if not self.chunks or self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            return []

        q_vec = self.tfidf_vectorizer.transform([question])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        combined_scores = tfidf_scores.copy()

        if self.faiss_index is not None and self.embedder is not None:
            try:
                q_emb = np.asarray(
                    self.embedder.encode([question], normalize_embeddings=True),
                    dtype=np.float32,
                )
                dense_scores, dense_indices = self.faiss_index.search(q_emb, len(self.chunks))
                dense_map = {int(idx): float(sc) for idx, sc in zip(dense_indices[0], dense_scores[0]) if idx >= 0}
                for i in range(len(self.chunks)):
                    # Blend lexical and dense similarity when both are available
                    d_score = max(0.0, dense_map.get(i, 0.0))
                    combined_scores[i] = 0.55 * tfidf_scores[i] + 0.45 * d_score
            except Exception as exc:
                logger.warning("FAISS search fallback to TF-IDF: %s", exc)

        ranked_indices = np.argsort(combined_scores)[::-1][:top_k]
        results: List[Tuple[Dict[str, Any], float]] = []
        for idx in ranked_indices:
            score = float(combined_scores[idx])
            if score > 0.0:
                results.append((self.chunks[int(idx)], score))
        return results

    @staticmethod
    def _has_meaningful_overlap(question: str, chunks_text: str) -> bool:
        """Ensure sufficient domain keyword overlap between question and top retrieved chunks."""
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "is", "are", "was", "were", "be", "been", "being", "the", "a", "an",
            "in", "on", "at", "to", "for", "of", "with", "by", "from", "and", "or",
            "should", "can", "could", "would", "do", "does", "did", "cause", "causes",
            "performed", "tell", "me", "about", "this", "that", "there", "manual",
            "current", "latest", "today", "now", "give", "explain", "describe",
        }
        q_tokens = {
            t for t in re.findall(r"[a-zA-Z0-9]+", question.lower()) if len(t) > 2 and t not in stopwords
        }
        if not q_tokens:
            return False
        doc_tokens = set(re.findall(r"[a-zA-Z0-9]+", chunks_text.lower()))

        matched = 0
        for qt in q_tokens:
            if qt in doc_tokens or any(
                dt.startswith(qt[:5]) or qt.startswith(dt[:5])
                for dt in doc_tokens
                if len(dt) >= 5 and len(qt) >= 5
            ):
                matched += 1

        required_matches = 1 if len(q_tokens) <= 2 else max(2, int(np.ceil(0.45 * len(q_tokens))))
        return matched >= required_matches

    def _synthesize_with_llm(self, question: str, context: str) -> Optional[str]:
        """Use OpenAI or Gemini LLM if API key is configured; return None otherwise."""
        system_prompt = (
            "You are PredictX Maintenance Assistant. Answer the user's question strictly and ONLY "
            "using the provided maintenance manual excerpts. Do not use outside knowledge. "
            f"If the answer is not explicitly present in the excerpts, respond exactly with: {NOT_FOUND_MESSAGE}"
        )
        user_prompt = f"Manual Excerpts:\n{context}\n\nQuestion: {question}"

        if OPENAI_API_KEY:
            try:
                from openai import OpenAI

                client = OpenAI(api_key=OPENAI_API_KEY)
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.0,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                return resp.choices[0].message.content.strip()
            except Exception as exc:
                logger.warning("OpenAI synthesis failed (%s); falling back to extractive mode.", exc)

        if GEMINI_API_KEY:
            try:
                from google import genai

                client = genai.Client(api_key=GEMINI_API_KEY)
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=f"{system_prompt}\n\n{user_prompt}",
                )
                if resp and resp.text:
                    return resp.text.strip()
            except Exception as exc:
                logger.warning("Gemini synthesis failed (%s); falling back to extractive mode.", exc)

        return None

    @staticmethod
    def _extractive_answer(question: str, retrieved: List[Tuple[Dict[str, Any], float]]) -> str:
        """Build a concise grounded answer directly from the highest-scoring manual passages."""
        q_words = set(re.findall(r"[a-zA-Z0-9]+", question.lower()))
        scored_lines: List[Tuple[float, str, str]] = []

        for chunk, chunk_score in retrieved:
            lines = [ln.strip() for ln in re.split(r"(?<=[.!?])\s+|\n+", chunk["text"]) if len(ln.strip()) > 12]
            for line in lines:
                l_words = set(re.findall(r"[a-zA-Z0-9]+", line.lower()))
                overlap = len(q_words & l_words)
                line_score = chunk_score + 0.12 * overlap
                scored_lines.append((line_score, line, chunk["source"]))

        scored_lines.sort(key=lambda x: x[0], reverse=True)
        selected: List[str] = []
        seen = set()
        for _, line, _ in scored_lines:
            norm = line.lower()
            if norm not in seen:
                seen.add(norm)
                selected.append(line)
            if len(selected) >= 4:
                break

        if not selected:
            return NOT_FOUND_MESSAGE

        body = "\n".join(f"- {s}" for s in selected)
        sources_used = ", ".join(sorted({c["source"] for c, _ in retrieved[:2]}))
        return f"Based on the uploaded maintenance manuals ({sources_used}):\n\n{body}"

    def ask(self, question: str, top_k: int = 4) -> Dict[str, Any]:
        """Answer a maintenance question strictly from uploaded manuals."""
        if not self.chunks:
            return {
                "question": question,
                "answer": NOT_FOUND_MESSAGE,
                "sources": [],
                "found_in_manuals": False,
            }

        retrieved = self.retrieve(question, top_k=top_k)
        if not retrieved:
            return {
                "question": question,
                "answer": NOT_FOUND_MESSAGE,
                "sources": [],
                "found_in_manuals": False,
            }

        best_score = retrieved[0][1]
        top_text = "\n".join(c["text"] for c, _ in retrieved[:2])

        if best_score < max(0.14, RAG_SIMILARITY_THRESHOLD * 0.65) or not self._has_meaningful_overlap(
            question, top_text
        ):
            return {
                "question": question,
                "answer": NOT_FOUND_MESSAGE,
                "sources": [],
                "found_in_manuals": False,
            }

        context_str = "\n\n---\n\n".join(
            f"[Source: {c['source']} | Chunk {c['chunk_id']}]\n{c['text']}" for c, _ in retrieved
        )

        llm_answer = self._synthesize_with_llm(question, context_str)
        answer = llm_answer if llm_answer else self._extractive_answer(question, retrieved)

        if NOT_FOUND_MESSAGE.lower() in answer.lower():
            return {
                "question": question,
                "answer": NOT_FOUND_MESSAGE,
                "sources": [],
                "found_in_manuals": False,
            }

        sources = [
            {
                "source": c["source"],
                "chunk_id": c["chunk_id"],
                "relevance_score": round(score, 4),
                "excerpt": c["text"][:260] + ("..." if len(c["text"]) > 260 else ""),
            }
            for c, score in retrieved
        ]
        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "found_in_manuals": True,
        }
