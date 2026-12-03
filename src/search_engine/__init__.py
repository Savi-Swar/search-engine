"""search-engine: inverted index + BM25, HNSW, hybrid fusion, reranking, cited answers.

The hot path lives in the Rust extension ``search_engine._core``; this package
adds dataset loading, evaluation and benchmarks around it.
"""

from search_engine._core import Hnsw, InvertedIndex, analyze

__all__ = ["Hnsw", "InvertedIndex", "analyze"]
