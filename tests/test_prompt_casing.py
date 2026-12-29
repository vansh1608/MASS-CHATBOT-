import pytest
from app.casing import (
    prompt_normalizer,
    prompt_cache,
    cached_prompt
)


def test_prompt_casing_canonical_preserves_tags():
    """Verify natural words are lowercased while industrial tags stay capitalized."""
    raw = "What Is The Operating Pressure Of Cdu-101 And Pt-101?"
    canonical = prompt_normalizer.to_canonical_prompt(raw)
    assert "cdu-101" not in canonical
    assert "CDU-101" in canonical
    assert "PT-101" in canonical
    assert canonical.startswith("what is the operating pressure")


def test_prompt_casing_title_case():
    """Verify title casing retains tag uppercase."""
    raw = "crude column cdu-101 feed rate"
    titled = prompt_normalizer.to_title_case(raw)
    assert "Crude Column CDU-101 Feed Rate" in titled


def test_prompt_casing_whitespace_and_punctuation():
    """Verify excessive whitespace and trailing punctuation are stripped."""
    raw = "   operating    temperature of    vdu-201???   "
    clean = prompt_normalizer.to_canonical_prompt(raw)
    assert clean == "operating temperature of VDU-201"


def test_prompt_cache_hit_and_miss():
    """Verify prompt caching stores and retrieves LLM generation."""
    prompt_cache.clear()
    prompt = "Operating range for transmitter PT-101"
    response_payload = "PT-101 operates between 0.0 and 10.0 bar."

    # Initial lookup is a miss
    miss = prompt_cache.get(prompt)
    assert miss is None

    # Store in cache
    key = prompt_cache.set(prompt, response_payload, ttl_seconds=60)
    assert key.startswith("prompt_cache:")

    # Second lookup is a hit
    hit = prompt_cache.get(prompt)
    assert hit is not None
    assert hit["response"] == response_payload

    # Check metrics
    metrics = prompt_cache.get_metrics()
    assert metrics["hits"] == 1
    assert metrics["misses"] == 1
    assert metrics["hit_ratio_percent"] == 50.0


def test_cached_prompt_decorator():
    """Verify @cached_prompt decorator caches function return."""
    call_count = 0

    @cached_prompt(ttl_seconds=60)
    def mock_llm_call(prompt: str, model="llama-3.3"):
        nonlocal call_count
        call_count += 1
        return f"Generated answer for {prompt} (call={call_count})"

    prompt = "What is the distillation capacity?"
    
    # First call triggers execution
    res1 = mock_llm_call(prompt)
    assert call_count == 1
    assert "call=1" in res1

    # Second call returns cached result without incrementing call_count
    res2 = mock_llm_call(prompt)
    assert call_count == 1
    assert res2 == res1
