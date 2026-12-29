#!/usr/bin/env python3
"""
Dedicated Clean Data Ingestion Script for MASS QA.
Performs clean collection wipe, parses all 10 documents in DATA/noisy_data,
applies structure-aware multimodal chunking, embeds via 3072-dim space,
stores in Qdrant Vector DB (mass_qa_multimodal), and builds BM25 index.
"""

import os
import sys
import time
import json
import uuid
import logfire
from datetime import datetime

# Add root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import get_embedding_dim
from app.ingestion.parsers import FallbackDocumentParser
from app.ingestion.vision.analyzer import StubVisionAnalyzer
from app.ingestion.chunker import MultimodalChunker
from app.ingestion.indexer import MultimodalQdrantIndexer
from rank_bm25 import BM25Okapi
import pickle
import re


def main():
    print("=" * 60)
    print("MASS QA: STARTING CLEAN DATA INGESTION PIPELINE")
    print("=" * 60)
    start_time = time.time()

    input_dir = "DATA/noisy_data"
    target_collection = settings.MULTIMODAL_QDRANT_COLLECTION

    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' does not exist.")
        sys.exit(1)

    # 1. Connect to Qdrant & Prepare Clean Collection
    print(f"\n[1/5] Connecting to Qdrant Cloud at {settings.QDRANT_URL}...")
    qdrant = QdrantClient(url=settings.QDRANT_URL, api_key=settings.QDRANT_API_KEY, timeout=60.0)

    dim = get_embedding_dim()
    print(f"[1/5] Wiping and creating collection '{target_collection}' ({dim}-dim, Cosine)...")
    if qdrant.collection_exists(target_collection):
        qdrant.delete_collection(target_collection)

    qdrant.create_collection(
        collection_name=target_collection,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )

    # Create Payload Indexes
    for field in ["document_id", "content_type", "page_number", "slide_number", "source_status", "source", "document_name"]:
        schema_type = models.PayloadSchemaType.INTEGER if "number" in field else models.PayloadSchemaType.KEYWORD
        qdrant.create_payload_index(collection_name=target_collection, field_name=field, field_schema=schema_type)
    print("[1/5] Collection and payload indexes initialized successfully.")

    # 2. Discover Documents
    files = []
    for root, _, filenames in os.walk(input_dir):
        for f in filenames:
            ext = f.lower().rsplit(".", 1)[-1]
            if ext in ("pdf", "pptx"):
                files.append(os.path.join(root, f))

    print(f"\n[2/5] Discovered {len(files)} documents in {input_dir}:")
    for f in files:
        print(f"  • {os.path.basename(f)} ({round(os.path.getsize(f)/1024, 1)} KB)")

    # 3. Parse and Chunk Documents
    print(f"\n[3/5] Parsing documents and generating structure-aware chunks...")
    parser = FallbackDocumentParser(vision_analyzer=StubVisionAnalyzer())
    chunker = MultimodalChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
    indexer = MultimodalQdrantIndexer(collection_name=target_collection)

    all_chunks = []
    total_text_elements = 0
    total_tables = 0
    total_images = 0

    for idx, file_path in enumerate(files, start=1):
        filename = os.path.basename(file_path)
        doc_id = f"DOC-{uuid.uuid5(uuid.NAMESPACE_DNS, filename).hex[:12]}"
        print(f"  [{idx}/{len(files)}] Parsing {filename}...")

        try:
            elements = parser.parse_document(file_path, doc_id, filename)
            t_count = sum(1 for e in elements if e.content_type == "text")
            tbl_count = sum(1 for e in elements if e.content_type == "table")
            img_count = sum(1 for e in elements if e.content_type in ("image", "diagram", "chart"))

            total_text_elements += t_count
            total_tables += tbl_count
            total_images += img_count

            doc_chunks = chunker.create_chunks(elements, file_path)
            all_chunks.extend(doc_chunks)
            print(f"      -> {len(elements)} elements extracted -> {len(doc_chunks)} chunks generated.")
        except Exception as e:
            print(f"      -> ERROR parsing {filename}: {e}")

    print(f"\n[3/5] Extraction Complete:")
    print(f"  • Total text elements: {total_text_elements}")
    print(f"  • Total tables:        {total_tables}")
    print(f"  • Total images:        {total_images}")
    print(f"  • Total chunks:        {len(all_chunks)}")

    # 4. Vectorize & Index into Qdrant
    print(f"\n[4/5] Vectorizing {len(all_chunks)} chunks and indexing into Qdrant ({target_collection})...")
    indexed_count = indexer.index_chunks(all_chunks)
    print(f"[4/5] Successfully indexed {indexed_count} vectors into Qdrant.")

    # 5. Build Local BM25 Index
    print(f"\n[5/5] Building synchronized local BM25 index on {len(all_chunks)} chunks...")
    bm25_dir = settings.BM25_INDEX_DIR
    os.makedirs(bm25_dir, exist_ok=True)

    def tokenize(text: str):
        if not text:
            return []
        tokens = re.findall(r"[a-zA-Z0-9_\-\.]+", text.lower())
        return [t.strip(".") for t in tokens if len(t.strip(".")) > 0]

    corpus = []
    chunk_metadata = []
    for c in all_chunks:
        tokens = tokenize(c.text)
        if not tokens:
            tokens = ["empty"]
        corpus.append(tokens)
        chunk_metadata.append({
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "document_name": c.document_name,
            "page_number": c.page_number,
            "slide_number": c.slide_number,
            "content_type": c.content_type,
            "section": c.section,
            "subsection": c.subsection,
            "source_path": c.source_path,
            "source_status": c.source_status,
            "text": c.text,
            "table_data": c.table_data
        })

    bm25_model = BM25Okapi(corpus)
    with open(os.path.join(bm25_dir, "index.pkl"), "wb") as f:
        pickle.dump({"model": bm25_model, "corpus_size": len(corpus), "chunk_metadata": chunk_metadata}, f)

    with open(os.path.join(bm25_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"collection": target_collection, "points_count": len(corpus), "built_at": datetime.now().isoformat()}, f, indent=2)

    print("[5/5] BM25 index built and saved successfully.")

    # Final Verification
    collection_info = qdrant.get_collection(target_collection)
    duration = time.time() - start_time

    print("\n" + "=" * 60)
    print("INGESTION & VECTOR STORAGE COMPLETE")
    print("=" * 60)
    print(f"Target Qdrant Collection: {target_collection}")
    print(f"Status:                   {collection_info.status.name}")
    print(f"Total Vectors in Qdrant:  {collection_info.points_count}")
    print(f"Vector Dimensions:        {collection_info.config.params.vectors.size}")
    print(f"BM25 Indexed Documents:   {len(corpus)}")
    print(f"Execution Duration:       {round(duration, 2)} seconds")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
