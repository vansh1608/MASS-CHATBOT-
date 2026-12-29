from importlib import import_module
import sys
from pathlib import Path

# Provide standard access to casing modules (handles spaces in filenames)
_prompt_mod = import_module("app.casing.prompt casing")
_resp_mod = import_module("app.casing.response casing ")
_ret_mod = import_module("app.casing.retrival casing")

PromptCasingNormalizer = _prompt_mod.PromptCasingNormalizer
prompt_normalizer = _prompt_mod.prompt_normalizer
PromptCache = _prompt_mod.PromptCache
prompt_cache = _prompt_mod.prompt_cache
cached_prompt = _prompt_mod.cached_prompt

ResponseCasingNormalizer = _resp_mod.ResponseCasingNormalizer
response_normalizer = _resp_mod.response_normalizer
ResponseCache = _resp_mod.ResponseCache
response_cache = _resp_mod.response_cache
cached_response = _resp_mod.cached_response

RetrievalCasingNormalizer = _ret_mod.RetrievalCasingNormalizer
retrieval_normalizer = _ret_mod.retrieval_normalizer
RetrievalCache = _ret_mod.RetrievalCache
retrieval_cache = _ret_mod.retrieval_cache
cached_retrieval = _ret_mod.cached_retrieval

__all__ = [
    "PromptCasingNormalizer",
    "prompt_normalizer",
    "PromptCache",
    "prompt_cache",
    "cached_prompt",
    "ResponseCasingNormalizer",
    "response_normalizer",
    "ResponseCache",
    "response_cache",
    "cached_response",
    "RetrievalCasingNormalizer",
    "retrieval_normalizer",
    "RetrievalCache",
    "retrieval_cache",
    "cached_retrieval",
]
