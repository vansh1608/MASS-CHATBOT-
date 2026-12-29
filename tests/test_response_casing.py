import pytest
from app.casing import (
    response_normalizer,
    response_cache,
    cached_response
)


def test_response_casing_header_normalization():
    """Verify Markdown headers are converted to title case while preserving equipment tags."""
    raw_markdown = (
        "## operating parameters of cdu-101 and p&id overview\n"
        "The crude distillation column operates continuously."
    )
    formatted = response_normalizer.to_canonical_response(raw_markdown)
    assert "## Operating Parameters of CDU-101 and P&ID Overview" in formatted


def test_response_casing_unit_standardization():
    """Verify engineering units are standardized (e.g. °C, kPa, mA)."""
    raw = "The transmitter operates at 4 to 20 ma with pressure rated at 150 kpa and temperature at 350 c."
    formatted = response_normalizer.normalize_engineering_units(raw)
    assert "4 to 20 mA" in formatted
    assert "150 kPa" in formatted
    assert "350 °C" in formatted


def test_response_casing_preserves_code_blocks():
    """Verify fenced code blocks remain untouched."""
    raw = (
        "### code example\n"
        "```python\n"
        "# preserve this exact code\n"
        "x = 100 * kpa\n"
        "```"
    )
    formatted = response_normalizer.to_canonical_response(raw)
    assert "### Code Example" in formatted
    assert "x = 100 * kpa" in formatted


def test_response_cache_hit_and_miss():
    """Verify ResponseCache stores and retrieves complete RAG responses."""
    response_cache.clear()
    query = "What is the operating pressure of CDU-101?"
    answer = "The operating pressure is 1.4 bar."
    citations = [{"document_name": "manual.pdf", "page": 4}]

    # 1. First lookup is a miss
    assert response_cache.get(query, top_k=5) is None

    # 2. Store response
    key = response_cache.set(
        query=query,
        answer=answer,
        citations=citations,
        confidence="high",
        top_k=5,
        ttl_seconds=60
    )
    assert key.startswith("response_cache:")

    # 3. Second lookup is a hit
    hit = response_cache.get(query, top_k=5)
    assert hit is not None
    assert hit["answer"] == answer
    assert hit["confidence"] == "high"
    assert len(hit["citations"]) == 1

    # 4. Check telemetry
    metrics = response_cache.get_metrics()
    assert metrics["hits"] == 1
    assert metrics["misses"] == 1
    assert metrics["hit_ratio_percent"] == 50.0


def test_cached_response_decorator():
    """Verify @cached_response decorator caches query executions."""
    call_count = 0

    @cached_response(ttl_seconds=60)
    def mock_answer_query(question: str, top_k: int = 5):
        nonlocal call_count
        call_count += 1
        return {
            "answer": f"Answer for '{question}' (call={call_count})",
            "citations": [{"source": "mock.pdf"}],
            "confidence": "high"
        }

    q = "What is the feed rate for CDU-101?"

    # First call executes function
    res1 = mock_answer_query(q, top_k=5)
    assert call_count == 1
    assert "call=1" in res1["answer"]

    # Second call returns from cache without calling function
    res2 = mock_answer_query(q, top_k=5)
    assert call_count == 1
    assert res2["answer"] == res1["answer"]
