# cyborgdb/__init__.py

"""CyborgDB: A vector database platform."""

# Re-export classes from client module
from .client.client import Client
from .client.async_client import AsyncClient

# Re-export public exception hierarchy
from .exceptions import (
    CyborgDBError,
    ValidationError,
    AuthenticationError,
    NotFoundError,
    ConflictError,
    RateLimitError,
    ServiceError,
    TransportError,
)

# MetadataResult is re-exported so callers can annotate query_metadata rows,
# mirroring cyborgdb_core's public surface.
from .client.encrypted_index import Collection, MetadataResult
from .client.async_encrypted_index import AsyncCollection
from ._deprecation import warn_deprecated as _warn_deprecated

# Re-export demo functionality
from .demo import get_demo_api_key

# Re-export sample dataset loader
from .datasets import (
    DEFAULT_SAMPLE_DATASET,
    SAMPLE_DATASETS_BASE_URL,
    SampleDataset,
    load_sample_dataset,
)

from importlib.metadata import PackageNotFoundError, version

# Try to import LangChain integration (optional dependency)
try:
    from .integrations.langchain import CyborgVectorStore
except ImportError:
    # Create a placeholder that raises a helpful error when accessed
    class CyborgVectorStore:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "CyborgVectorStore requires LangChain dependencies. "
                "Please install them with: pip install cyborgdb[langchain]"
            )

        def __class_getitem__(cls, item):
            raise ImportError(
                "CyborgVectorStore requires LangChain dependencies. "
                "Please install them with: pip install cyborgdb[langchain]"
            )


try:
    __version__ = version("cyborgdb")
except PackageNotFoundError:
    __version__ = "0.0.0.dev0"

# Deprecated class names, and the classes that replaced them.
_DEPRECATED_NAMES = {
    "EncryptedIndex": ("Collection", Collection),
    "AsyncEncryptedIndex": ("AsyncCollection", AsyncCollection),
}


def __getattr__(name: str):
    if name in _DEPRECATED_NAMES:
        new_name, value = _DEPRECATED_NAMES[name]
        _warn_deprecated(name, new_name)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Client",
    "Collection",
    "AsyncClient",
    "AsyncCollection",
    "MetadataResult",
    "CyborgVectorStore",
    "get_demo_api_key",
    "load_sample_dataset",
    "SampleDataset",
    "SAMPLE_DATASETS_BASE_URL",
    "DEFAULT_SAMPLE_DATASET",
    "__version__",
    "CyborgDBError",
    "ValidationError",
    "AuthenticationError",
    "NotFoundError",
    "ConflictError",
    "RateLimitError",
    "ServiceError",
    "TransportError",
]
