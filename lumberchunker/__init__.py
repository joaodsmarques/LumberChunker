"""LumberChunker's public, dependency-free segmentation API."""

from .core import (Cancelled, Config, DemoProvider, Provider, ProviderError, SegmentationError,
                   segment)
from .documents import Document, load_document
from .providers import GeminiProvider, OpenAIProvider, make_provider
from .results import export_result

__version__ = "0.1.0"
__all__ = ["Cancelled", "Config", "DemoProvider", "Document", "GeminiProvider", "OpenAIProvider",
           "Provider", "ProviderError", "SegmentationError", "export_result", "load_document",
           "make_provider", "segment"]
