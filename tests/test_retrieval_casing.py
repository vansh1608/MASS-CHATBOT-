import pytest
from app.services.retrieval.models import RetrievalCandidate
from app.casing import (
    retrieval_normalizer,
    retrieval_cache,
    cached_retrieval
)


def test_retrieval_casing_query_canonicalization():
    """Verify search queries preserve engineering tags while lowercasing general words."""
    query = "Operating Pressure Limits For Cdu-101 And Pt-101 In P&id?"
    canonical = retrieval_normalizer.to_canonical_search_query(query)
    assert "CDU-101" in canonical
    assert "PT-101" in canonical
    assert "P&ID" in canonical
    assert canonical.startswith("operating pressure limits for")
    assert not canonical.endswith("?")


def test_retrieval_casing_chunk_text_healing():
    """Verify broken OCR hyphenations and curly quotes are normalized."""
    raw_ocr = (
        "The crude distil-\nlation column operates under continuous con-\r\n ditions. "
        "“Safety standards” apply."
    )
    cleaned = retrieval_normalizer.normalize_chunk_text(raw_ocr)
    assert "distillation" in cleaned
    assert "conditions" in cleaned
    assert '"Safety standards"' in cleaned


def test_retrieval_cache_hit_and_miss():
    """Verify RetrievalCache stores and restores RetrievalCandidate objects."""
    retrieval_cache.clear()
    query = "CDU-101 atmospheric distillation pressure"

    candidate = RetrievalCandidate(
        point_id="pt-101",
        chunk_id="chk-101",
        document_id="doc-101",
        document_name="Refinery_CDU.pdf",
        score=0.92,
        text="CDU-101 operates at 1.4 bar atmospheric pressure.",
        page_number=4
    )

    # 1. First lookup is a miss
    assert retrieval_cache.get(query, top_k=5) is None

    # 2. Store in cache
    key = retrieval_cache.set(query=query, candidates=[candidate], top_k=5, ttl_seconds=60)
    assert key.startswith("retrieval_cache:")

    # 3. Second lookup is a hit
    hits = retrieval_cache.get(query, top_k=5, as_candidates=True)
    assert hits is not None
    assert len(hits) == 1
    assert isinstance(hits[0], RetrievalCandidate)
    assert hits[0].chunk_id == "chk-101"
    assert hits[0].document_name == "Refinery_CDU.pdf"
    assert hits[0].score == 0.92

    # 4. Check telemetry
    metrics = retrieval_cache.get_metrics()
    assert metrics["hits"] == 1
    assert metrics["misses"] == 1
    assert metrics["hit_ratio_percent"] == 50.0


def test_cached_retrieval_decorator():
    """Verify @cached_retrieval decorator eliminates duplicate retrieval calls."""
    call_count = 0

    @cached_retrieval(ttl_seconds=60)
    def mock_retrieve(query: str, top_k: int = 5, mode: str = "auto"):
        nonlocal call_count
        call_count += 1
        return [
            RetrievalCandidate(
                point_id=f"p-{call_count}",
                chunk_id=f"c-{call_count}",
                document_id="d-1",
                document_name="Test.pdf",
                text=f"Candidate for {query} (call={call_count})"
            )
        ]

    q = "What is the signal path for PT-101?"

    # First call runs retrieval
    res1 = mock_retrieve(q, top_k=5)
    assert call_count == 1
    assert "call=1" in res1[0].text

    # Second call returns cached candidates without executing function
    res2 = mock_retrieve(q, top_k=5)
    assert call_count == 1
    assert res2[0].chunk_id == res1[0].chunk_id
