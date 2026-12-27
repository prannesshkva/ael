"""
Ael Engine — Universal Hybrid Frontier Context & API Accelerator (ISOM-R2)
==========================================================================
AGPL-3.0-or-later Open Source • Copyright (c) 2026 Prannessh K. V. A.
"""

__version__ = "2.4.0"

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
    """Lazily loads Phase-B PyTorch in-model KV memory classes (`ISOMR2KVMemory`, `UniversalISOMR2Streamer`, `DifferentiableCayleyManifold`)."""
    from ael_engine.neural_kv import (
        DifferentiableCayleyManifold,
        ISOMR2KVMemory,
        UniversalISOMR2Streamer,
    )
    return DifferentiableCayleyManifold, ISOMR2KVMemory, UniversalISOMR2Streamer
