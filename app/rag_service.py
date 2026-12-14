"""
RAG retrieval service with RBAC filtering.

Queries vector DB with user's access level and department filter.
Returns top-k relevant chunks.
"""

import logging
import os
import time
import uuid
from typing import List, Dict, Any

from sentence_transformers import SentenceTransformer
import chromadb

from app.exceptions import RetrievalError
from app.rbac import build_rbac_filter

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================
CHROMA_COLLECTION = "policy_docs"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 5  # number of chunks to retrieve
MAX_COSINE_DISTANCE = 0.40  # lower is closer; tune against representative questions
SUPPORTING_COSINE_DISTANCE = 0.45
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


class RAGService:
    """RAG service with RBAC-aware retrieval."""

    def __init__(self):
        try:
            self.client = chromadb.PersistentClient(path=CHROMA_PATH)
            self.collection = self.client.get_collection(name=CHROMA_COLLECTION)
            self.model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception as exc:
            logger.exception("Failed to initialize the retrieval service")
            raise RetrievalError(
                "Could not initialize Chroma or the embedding model. "
                "If the Chroma collection is missing, run `python ingest.py`."
            ) from exc

    def retrieve(
        self,
        query: str,
        user: Dict[str, Any],
        request_id: str = "",
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks with RBAC filter applied at DB layer.

        Args:
            query: User's question
            user: Dict with "department" and "level" from JWT

        Returns:
            List of chunks with metadata
        """
        request_id = request_id or uuid.uuid4().hex[:8]
        retrieval_started = time.perf_counter()
        try:
            rbac_filter = build_rbac_filter(user)

            embedding_started = time.perf_counter()
            query_vector = self.model.encode(query).tolist()
            logger.info(
                "RAG request=%s query embedded dimensions=%d elapsed_ms=%.1f",
                request_id,
                len(query_vector),
                (time.perf_counter() - embedding_started) * 1000,
            )

            query_started = time.perf_counter()
            results = self.collection.query(
                query_embeddings=[query_vector],
                n_results=TOP_K,
                where=rbac_filter,
            )
            logger.info(
                "RAG request=%s vector query completed elapsed_ms=%.1f top_k=%d",
                request_id,
                (time.perf_counter() - query_started) * 1000,
                TOP_K,
            )

            documents = results["documents"][0] if results["documents"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            strong_sources = {
                metadatas[i]["source_file"]
                for i, distance in enumerate(distances)
                if i < len(metadatas) and distance <= MAX_COSINE_DISTANCE
            }

            chunks = []
            for i, doc in enumerate(documents):
                distance = distances[i]
                metadata = metadatas[i]
                source_file = metadata["source_file"]
                is_strong_match = distance <= MAX_COSINE_DISTANCE
                is_supporting_chunk = (
                    source_file in strong_sources
                    and distance <= SUPPORTING_COSINE_DISTANCE
                )
                accepted = is_strong_match or is_supporting_chunk
                decision = (
                    "kept_strong"
                    if is_strong_match
                    else "kept_supporting"
                    if is_supporting_chunk
                    else "filtered_by_distance"
                )
                preview = " ".join(doc.split())[:160]
                logger.info(
                    "RAG request=%s candidate rank=%d distance=%.6f decision=%s "
                    "source=%s page=%s chunk=%s chars=%d preview=%r",
                    request_id,
                    i + 1,
                    distance,
                    decision,
                    source_file,
                    metadata.get("page", "unknown"),
                    metadata.get("chunk_index", "unknown"),
                    len(doc),
                    preview,
                )
                if not accepted:
                    continue

                chunks.append({
                    "text": doc,
                    "department": metadata["department"],
                    "access_level": metadata["access_level"],
                    "source_file": source_file,
                    "page": metadata["page"],
                    "chunk_index": metadata.get("chunk_index"),
                    "score": distance,
                })

            nearest_distance = min(distances, default=None)
            logger.info(
                "RAG request=%s complete kept=%d candidates=%d nearest_distance=%s "
                "strong_cutoff=%.2f supporting_cutoff=%.2f elapsed_ms=%.1f",
                request_id,
                len(chunks),
                len(documents),
                f"{nearest_distance:.3f}" if nearest_distance is not None else "none",
                MAX_COSINE_DISTANCE,
                SUPPORTING_COSINE_DISTANCE,
                (time.perf_counter() - retrieval_started) * 1000,
            )

            return chunks
        except Exception as exc:
            logger.exception("RAG request=%s retrieval failed", request_id)
            raise RetrievalError(
                "Could not retrieve policy documents. If the Chroma collection "
                "is missing, run `python ingest.py`."
            ) from exc
