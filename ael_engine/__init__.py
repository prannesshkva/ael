"""
Ael Engine — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)
==========================================================================
AGPL-3.0-or-later Open Source • Copyright (c) 2026 Prannessh K. V. A.
"""

__version__ = "2.5.0"

from ael_engine.manifold import (
    ContinuousSOLieManifold,
    DualTierISOMR2Manifold,
    ManifoldRetrievalResult,
    RadixChunkDeltaCache,
)

__all__ = [
    "__version__",
    "ContinuousSOLieManifold",
    "DualTierISOMR2Manifold",
    "ManifoldRetrievalResult",
    "RadixChunkDeltaCache",
    "load_neural_kv_components",
]


def load_neural_kv_components():
    """Lazily loads PyTorch 4-paradigm ISOM-R2 memory classes (Transformers, Hybrid/Pure SSMs, and Diffusion LLMs)."""
    from ael_engine.neural_kv import (
        DifferentiableCayleyManifold,
        HiddenStateISOMR2Bank,
        ISOMR2DiffusionLLMStreamer,
        ISOMR2KVMemory,
        ISOMR2SSMMemoryStreamer,
        UniversalISOMR2Streamer,
    )
    return (
        DifferentiableCayleyManifold,
        ISOMR2KVMemory,
        UniversalISOMR2Streamer,
        ISOMR2SSMMemoryStreamer,
        ISOMR2DiffusionLLMStreamer,
        HiddenStateISOMR2Bank,
    )
