"""
MASS Memory Subsystem.

Provides:
- ShortTermMemory: Bounded, token-aware conversational working memory with entity tracking and rolling summary.
- ShortTermMemoryManager: Session-scoped memory lifecycle & multi-tier cache persistence.
"""

import importlib

# Dynamic import to handle space in 'short term.py' and 'long term.py'
_stm_module = importlib.import_module("app.memory.short term")
_ltm_module = importlib.import_module("app.memory.long term")

# Short Term Memory
MemoryTurn = _stm_module.MemoryTurn
ShortTermMemory = _stm_module.ShortTermMemory
ShortTermMemoryManager = _stm_module.ShortTermMemoryManager
short_term_memory_manager = _stm_module.short_term_memory_manager
short_term_memory = _stm_module.short_term_memory
get_short_term_memory = _stm_module.get_short_term_memory

# Long Term Memory
EpisodicMemoryRecord = _ltm_module.EpisodicMemoryRecord
UserProfile = _ltm_module.UserProfile
LongTermMemory = _ltm_module.LongTermMemory
long_term_memory = _ltm_module.long_term_memory
get_long_term_memory = _ltm_module.get_long_term_memory

__all__ = [
    # Short Term
    "MemoryTurn",
    "ShortTermMemory",
    "ShortTermMemoryManager",
    "short_term_memory_manager",
    "short_term_memory",
    "get_short_term_memory",
    # Long Term
    "EpisodicMemoryRecord",
    "UserProfile",
    "LongTermMemory",
    "long_term_memory",
    "get_long_term_memory",
]

