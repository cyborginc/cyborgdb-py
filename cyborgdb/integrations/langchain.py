"""
LangChain integration for CyborgDB Python SDK.

This module provides a LangChain VectorStore implementation for CyborgDB,
enabling seamless integration with LangChain applications.

Requirements:
    pip install cyborgdb[langchain]
"""

import json
import uuid
import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore, VectorStoreRetriever
    from sentence_transformers import SentenceTransformer

    # Import CyborgDB components
    from cyborgdb import (
        Client,
        Collection,
    )
    from cyborgdb._deprecation import renamed_argument, warn_deprecated

    class CyborgVectorStore(VectorStore):
        """
        CyborgDB vector store for LangChain.

        This class provides a LangChain-compatible interface to CyborgDB's
        encrypted vector storage, supporting all standard vector store operations
        including similarity search, metadata filtering, and document management.

        Note: Document content is stored in the metadata field under the
        reserved key "_content". This keeps the original metadata separate and
        accessible, and stays readable by stores written by earlier releases.

        Attributes:
            collection_name: Name of the CyborgDB collection
            collection: The underlying Collection instance
            client: CyborgDB client instance

        ``index_name``, ``index_key`` and ``index`` are deprecated names for
        ``collection_name``, ``encryption_key`` and ``collection``.
        """

        @staticmethod
        def generate_key(save: bool = False) -> bytes:
            """
            Generate a secure 32-byte encryption key for a CyborgDB collection.

            Returns:
                bytes: A cryptographically secure 32-byte key.
            """
            return Client.generate_key(save=save)

        @staticmethod
        def _validate_encryption_key(encryption_key: bytes) -> None:
            """
            Validate that encryption_key is a proper 32-byte encryption key.

            Args:
                encryption_key: The encryption key to validate

            Raises:
                TypeError: If encryption_key is not bytes type
                ValueError: If encryption_key is not exactly 32 bytes
            """
            if not isinstance(encryption_key, bytes):
                raise TypeError(
                    f"encryption_key must be bytes, got {type(encryption_key).__name__}. "
                    f"Use Client.generate_key() to create a secure 32-byte key."
                )

            if len(encryption_key) != 32:
                raise ValueError(
                    f"encryption_key must be exactly 32 bytes, got {len(encryption_key)} bytes. "
                    f"Use Client.generate_key() to create a secure 32-byte key."
                )

        def __init__(
            self,
            collection_name: Optional[str] = None,
            encryption_key: Optional[bytes] = None,
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            embedding: Optional[Union[str, Embeddings, SentenceTransformer]] = None,
            dimension: Optional[int] = None,
            metric: str = "cosine",
            verify_ssl: Optional[bool] = None,
            *,
            index_name: Optional[str] = None,
            index_key: Optional[bytes] = None,
        ) -> None:
            """
            Initialize a CyborgVectorStore.

            Args:
                collection_name: Name for the collection
                encryption_key: 32-byte encryption key for the collection
                api_key: API key for CyborgDB authentication. Pass ``None``
                    when the service has authentication disabled (no
                    ``CYBORGDB_ROOT_API_KEY`` set).
                base_url: URL of the CyborgDB API server
                embedding: Embedding model - can be:
                    - String model name (for SentenceTransformer)
                    - SentenceTransformer instance
                    - LangChain Embeddings instance
                dimension: Embedding dimension (auto-detected if not provided)
                metric: Distance metric - "cosine", "euclidean", or "squared_euclidean"
                verify_ssl: SSL verification (None for auto-detect, True/False to override)
                index_name: Deprecated name for ``collection_name``.
                index_key: Deprecated name for ``encryption_key``.

            Raises:
                ValueError: If required parameters are invalid, both names of a
                    renamed argument are passed, or collection creation fails
            """
            collection_name = renamed_argument(
                "collection_name", collection_name, "index_name", index_name
            )
            encryption_key = renamed_argument(
                "encryption_key", encryption_key, "index_key", index_key
            )
            if collection_name is None:
                raise TypeError("CyborgVectorStore requires collection_name")
            if base_url is None:
                raise TypeError("CyborgVectorStore requires base_url")
            if embedding is None:
                raise TypeError("CyborgVectorStore requires embedding")
            self._validate_encryption_key(encryption_key)

            self.collection_name = collection_name
            self.encryption_key = encryption_key

            # Set up embedding model
            self._setup_embedding_model(embedding)

            # Create client
            self.client = Client(
                base_url=base_url, api_key=api_key, verify_ssl=verify_ssl
            )

            # Initialize or load the collection
            self._initialize_collection(dimension=dimension, metric=metric)

        @property
        def index_name(self) -> str:
            """Deprecated: use ``collection_name``."""
            warn_deprecated("index_name", "collection_name")
            return self.collection_name

        @index_name.setter
        def index_name(self, value: str) -> None:
            warn_deprecated("index_name", "collection_name")
            self.collection_name = value

        @property
        def index_key(self) -> bytes:
            """Deprecated: use ``encryption_key``."""
            warn_deprecated("index_key", "encryption_key")
            return self.encryption_key

        @index_key.setter
        def index_key(self, value: bytes) -> None:
            warn_deprecated("index_key", "encryption_key")
            self.encryption_key = value

        @property
        def index(self) -> Collection:
            """Deprecated: use ``collection``."""
            warn_deprecated("index", "collection")
            return self.collection

        @index.setter
        def index(self, value: Collection) -> None:
            warn_deprecated("index", "collection")
            self.collection = value

        def _setup_embedding_model(
            self, embedding: Union[str, Embeddings, SentenceTransformer]
        ) -> None:
            """Configure the embedding model."""
            if isinstance(embedding, str):
                self.embedding_model_name = embedding
                self.embedding_model = None  # Lazy load
            else:
                self.embedding_model = embedding
                self.embedding_model_name = (
                    getattr(embedding, "model_name", "")
                    if hasattr(embedding, "model_name")
                    else ""
                )

        def _initialize_collection(
            self,
            dimension: Optional[int],
            metric: str,
        ) -> None:
            """Initialize or load the CyborgDB collection."""
            # Check if the collection already exists
            try:
                existing = self.client.list_collections()
                exists = self.collection_name in existing
            except Exception as e:
                exists = False
                warnings.warn(
                    f"Could not check if collection exists: {e}", RuntimeWarning
                )

            if exists:
                self._load_existing_collection()
            else:
                self._create_new_collection(dimension, metric)

        def _load_existing_collection(self) -> None:
            """Load an existing collection."""
            self.collection = Collection(
                collection_name=self.collection_name,
                encryption_key=self.encryption_key,
                api=self.client.api,
                api_client=self.client.api_client,
            )

        def _create_new_collection(
            self,
            dimension: Optional[int],
            metric: Optional[str],
        ) -> None:
            """Create a new collection."""
            # Determine embedding dimension
            if dimension is None:
                dimension = self._detect_embedding_dimension()

            self.collection = self.client.create_collection(
                collection_name=self.collection_name,
                encryption_key=self.encryption_key,
                dimension=dimension,
                embedding_model=self.embedding_model_name
                if self.embedding_model_name
                else None,
                metric=metric,
            )

        def _detect_embedding_dimension(self) -> int:
            """Helper to detect the embedding dimension from the model."""
            # Lazy load if needed
            if self.embedding_model is None and self.embedding_model_name:
                self.embedding_model = SentenceTransformer(self.embedding_model_name)

            if self.embedding_model is None:
                raise RuntimeError(
                    "No embedding model provided and dimension not specified"
                )

            # Try different methods to get dimension
            if hasattr(self.embedding_model, "get_sentence_embedding_dimension"):
                return self.embedding_model.get_sentence_embedding_dimension()
            elif hasattr(self.embedding_model, "embed_query"):
                dummy = self.embedding_model.embed_query("dimension check")
                return (
                    len(dummy)
                    if isinstance(dummy, list)
                    else np.asarray(dummy).shape[0]
                )
            else:
                # Try encode method
                dummy = self.embedding_model.encode(["dimension check"])[0]
                return (
                    len(dummy)
                    if isinstance(dummy, list)
                    else np.asarray(dummy).shape[0]
                )

        def get_embeddings(self, texts: Union[str, List[str]]) -> np.ndarray:
            """
            Helper to generate embeddings for the given texts.

            Args:
                texts: Single text string or list of texts

            Returns:
                1D array for single text, 2D array for multiple texts
            """
            # Lazy load model if needed
            if self.embedding_model is None and self.embedding_model_name:
                self.embedding_model = SentenceTransformer(self.embedding_model_name)

            if self.embedding_model is None:
                raise RuntimeError("No embedding model available")

            is_single = isinstance(texts, str)
            texts_list = [texts] if is_single else texts

            # Generate embeddings based on model type
            if hasattr(self.embedding_model, "encode") and hasattr(
                self.embedding_model, "get_sentence_embedding_dimension"
            ):
                # SentenceTransformer
                embeddings = self.embedding_model.encode(
                    texts_list, convert_to_numpy=True
                )
            elif hasattr(self.embedding_model, "embed_documents") and hasattr(
                self.embedding_model, "embed_query"
            ):
                # LangChain Embeddings
                if is_single:
                    raw = self.embedding_model.embed_query(texts)
                    embeddings = np.array(raw, dtype=np.float32)[None, :]
                else:
                    raw = self.embedding_model.embed_documents(texts_list)
                    embeddings = np.array(raw, dtype=np.float32)
            elif callable(self.embedding_model):
                # Generic callable
                embeddings = self.embedding_model(texts_list)
                if not isinstance(embeddings, np.ndarray):
                    embeddings = np.array(embeddings, dtype=np.float32)
            else:
                raise TypeError(
                    f"Unsupported embedding model type: {type(self.embedding_model)}"
                )

            return embeddings[0] if is_single else embeddings

        def add_texts(
            self,
            texts: Iterable[str],
            metadatas: Optional[List[dict]] = None,
            ids: Optional[List[str]] = None,
            **kwargs,
        ) -> List[str]:
            """
            Add texts to the vector store.

            Args:
                texts: Texts to add
                metadatas: Optional metadata for each text
                ids: Optional IDs for each text (generated if not provided)
                **kwargs: Additional arguments including:
                    - embeddings: Optional pre-computed embeddings for each text. If provided,
                      skips embedding generation. Should be a list of vectors or numpy array
                      with shape (num_texts, dimension)

            Returns:
                List of IDs for the added texts

            Raises:
                ValueError: If lengths of texts, metadatas, ids, or embeddings don't match
            """
            texts_list = list(texts)
            num_texts = len(texts_list)

            if num_texts == 0:
                return []

            # Validate or generate IDs
            if ids is not None:
                if len(ids) != num_texts:
                    raise ValueError("Length of ids must match length of texts")
                id_list = list(ids)
            else:
                id_list = [str(uuid.uuid4()) for _ in range(num_texts)]

            # Validate metadata
            if metadatas is not None and len(metadatas) != num_texts:
                raise ValueError("Length of metadatas must match length of texts")

            # Handle embeddings - either use provided vectors or generate them
            embeddings = kwargs.get("embeddings", None)
            if embeddings is not None:
                # Validate provided embeddings
                if isinstance(embeddings, np.ndarray):
                    if embeddings.shape[0] != num_texts:
                        raise ValueError(
                            f"Number of embeddings ({embeddings.shape[0]}) must match number of texts ({num_texts})"
                        )
                    vectors = embeddings
                else:
                    # Assume it's a list of lists
                    if len(embeddings) != num_texts:
                        raise ValueError(
                            f"Number of embeddings ({len(embeddings)}) must match number of texts ({num_texts})"
                        )
                    vectors = np.array(embeddings, dtype=np.float32)
            else:
                # Generate embeddings from texts
                vectors = self.get_embeddings(texts_list)

            # Build items for upsert
            items = []
            for i in range(num_texts):
                # Handle both numpy arrays and lists for vectors
                if hasattr(vectors, "shape"):
                    vector = (
                        vectors[i].tolist()
                        if len(vectors.shape) > 1
                        else vectors.tolist()
                    )
                else:
                    # vectors is likely a list of lists or a list
                    vector = (
                        vectors[i] if isinstance(vectors[i], list) else [vectors[i]]
                    )
                item = {"id": id_list[i], "vector": vector}

                # The text goes in metadata under a reserved key, where
                # stores written by earlier releases also keep it.
                if metadatas is not None and metadatas[i]:
                    item["metadata"] = metadatas[i].copy()
                    item["metadata"]["_content"] = texts_list[i]
                else:
                    item["metadata"] = {"_content": texts_list[i]}

                items.append(item)

            self.collection.upsert(items)

            return id_list

        def add_documents(
            self,
            documents: List[Document],
            ids: Optional[List[str]] = None,
            **kwargs,
        ) -> List[str]:
            """
            Add documents to the vector store.

            Args:
                documents: Documents to add
                ids: Optional IDs for documents
                **kwargs: Additional arguments including:
                    - embeddings: Optional pre-computed embeddings for each document. If provided,
                      skips embedding generation. Should be a list of vectors or numpy array
                      with shape (num_documents, dimension)

            Returns:
                List of IDs for the added documents
            """
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            return self.add_texts(texts, metadatas, ids=ids, **kwargs)

        def delete(
            self,
            ids: Optional[List[str]] = None,
            delete_collection: Optional[bool] = None,
            *,
            delete_index: Optional[bool] = None,
        ) -> bool:
            """
            Delete documents or the entire collection.

            Args:
                ids: IDs of documents to delete (if None and
                    delete_collection=False, returns False)
                delete_collection: If True, deletes the entire collection
                delete_index: Deprecated name for ``delete_collection``.

            Returns:
                True if operation succeeded, False otherwise
            """
            # None means not passed, so passing both names fails even with False.
            delete_collection = bool(
                renamed_argument(
                    "delete_collection",
                    delete_collection,
                    "delete_index",
                    delete_index,
                )
            )
            try:
                if delete_collection:
                    self.collection.delete_collection()
                    return True
                elif ids is not None and len(ids) > 0:
                    self.collection.delete(ids)
                    return True
                else:
                    return False
            except Exception as e:
                warnings.warn(f"Delete operation failed: {e}")
                return False

        def get(self, ids: List[str]) -> List[Document]:
            """
            Retrieve documents by their IDs.

            Args:
                ids: List of document IDs to retrieve

            Returns:
                List of Documents
            """
            items = self.collection.get(ids, include=["metadata"])

            docs = []
            for item in items:
                metadata = item.get("metadata", {})

                # Parse metadata if it's a string
                if isinstance(metadata, str):
                    try:
                        metadata = json.loads(metadata)
                    except json.JSONDecodeError:
                        metadata = {"raw": metadata}

                # Extract content from metadata
                metadata_copy = metadata.copy() if isinstance(metadata, dict) else {}
                content = metadata_copy.pop("_content", "")

                docs.append(Document(page_content=content, metadata=metadata_copy))

            return docs

        def list_ids(self):
            """
            List all document IDs in the vector store.

            Returns:
                List of document IDs
            """
            return self.collection.list_ids()

        def _transform_filter(self, filter: Optional[Dict]) -> Dict:
            """
            Transform a filter dict into the format expected by CyborgDB.

            CyborgDB expects filters with exactly one top-level filter operator.
            If the filter has multiple keys (e.g., {"category": "AI", "source": "research"}),
            this method wraps them in an $and operator.

            Args:
                filter: Optional metadata filter dict

            Returns:
                Transformed filter dict compatible with CyborgDB
            """
            if not filter:
                return {}

            # Check if filter already has a top-level operator
            filter_operators = {
                "$and",
                "$or",
                "$not",
                "$eq",
                "$ne",
                "$gt",
                "$gte",
                "$lt",
                "$lte",
                "$in",
                "$nin",
            }
            top_level_keys = set(filter.keys())

            # If filter has exactly one key that's an operator, return as-is
            if len(top_level_keys) == 1 and top_level_keys.issubset(filter_operators):
                return filter

            # If filter has multiple keys (field conditions), wrap in $and
            if len(filter) > 1:
                return {"$and": [{k: v} for k, v in filter.items()]}

            # Single field condition - return as-is
            return filter

        def _execute_query(
            self,
            query: Union[str, List[float]],
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            n_probes: Optional[int] = None,
        ) -> List[Dict[str, Any]]:
            """
            Execute a search query.

            Args:
                query: Query text or embedding vector
                k: Number of results to return
                filter: Optional metadata filter
                n_probes: Number of probes for search

            Returns:
                List of result dictionaries
            """
            filter = self._transform_filter(filter)

            if isinstance(query, str):
                # Text query - generate embedding
                embedding = self.get_embeddings(query)
                results = self.collection.query(
                    query_vectors=embedding,
                    top_k=k,
                    n_probes=n_probes,
                    filters=filter,
                    include=["distance", "metadata"],
                    greedy=False,
                )
            else:
                # Vector query
                results = self.collection.query(
                    query_vectors=query,
                    top_k=k,
                    n_probes=n_probes,
                    filters=filter,
                    include=["distance", "metadata"],
                    greedy=False,
                )

            # Handle batch query results
            if (
                isinstance(results, list)
                and len(results) > 0
                and isinstance(results[0], list)
            ):
                results = results[0]

            return results if results else []

        def similarity_search(
            self,
            query: str,
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Document]:
            """
            Search for documents similar to the query.

            Args:
                query: Query text
                k: Number of results to return
                filter: Optional metadata filter
                **kwargs: Additional arguments (n_probes can be specified)

            Returns:
                List of similar documents
            """
            n_probes = kwargs.get("n_probes", None)
            results = self._execute_query(query, k, filter, n_probes)

            docs = []
            for item in results:
                metadata = item.get("metadata", {})

                if isinstance(metadata, str):
                    try:
                        metadata = json.loads(metadata)
                    except json.JSONDecodeError:
                        metadata = {"raw": metadata}

                # Extract content from metadata
                metadata_copy = metadata.copy() if isinstance(metadata, dict) else {}
                content = metadata_copy.pop("_content", "")

                docs.append(Document(page_content=content, metadata=metadata_copy))

            return docs

        def similarity_search_with_score(
            self,
            query: str,
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Tuple[Document, float]]:
            """
            Search for documents with similarity scores.

            Args:
                query: Query text
                k: Number of results to return
                filter: Optional metadata filter
                **kwargs: Additional arguments

            Returns:
                List of (document, score) tuples
            """
            n_probes = kwargs.get("n_probes", None)
            results = self._execute_query(query, k, filter, n_probes)

            docs_with_scores = []
            for item in results:
                metadata = item.get("metadata", {})

                if isinstance(metadata, str):
                    try:
                        metadata = json.loads(metadata)
                    except json.JSONDecodeError:
                        metadata = {"raw": metadata}

                # Extract content from metadata (consistent with other methods)
                metadata_copy = metadata.copy() if isinstance(metadata, dict) else {}
                content = metadata_copy.pop("_content", "")

                doc = Document(page_content=content, metadata=metadata_copy)

                # Convert distance to similarity score
                distance = item.get("distance", 0.0)
                similarity = self._normalize_score(distance)

                docs_with_scores.append((doc, similarity))

            return docs_with_scores

        def similarity_search_by_vector(
            self,
            embedding: List[float],
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Document]:
            """
            Search for documents similar to an embedding vector.

            Args:
                embedding: Query embedding vector
                k: Number of results to return
                filter: Optional metadata filter
                **kwargs: Additional arguments

            Returns:
                List of similar documents
            """
            n_probes = kwargs.get("n_probes", None)
            results = self._execute_query(embedding, k, filter, n_probes)

            docs = []
            for item in results:
                metadata = item.get("metadata", {})

                if isinstance(metadata, str):
                    try:
                        metadata = json.loads(metadata)
                    except json.JSONDecodeError:
                        metadata = {"raw": metadata}

                # Extract content from metadata
                metadata_copy = metadata.copy() if isinstance(metadata, dict) else {}
                content = metadata_copy.pop("_content", "")

                docs.append(Document(page_content=content, metadata=metadata_copy))

            return docs

        def _normalize_score(self, distance: float) -> float:
            """
            Convert distance to similarity score [0, 1].

            Args:
                distance: Distance value from query

            Returns:
                Normalized similarity score
            """
            # Read the metric off the collection; default to cosine on any
            # describe failure (network, missing collection, etc.).
            try:
                metric = self.collection.metric
            except Exception:
                metric = "cosine"

            if metric == "cosine":
                # Cosine distance: 0 (identical) to 2 (opposite)
                return max(0.0, 1.0 - (distance / 2.0))
            elif metric == "euclidean":
                # Euclidean: exponential decay
                return np.exp(-distance)
            elif metric == "squared_euclidean":
                # Squared Euclidean: exponential decay with sqrt
                return np.exp(-np.sqrt(distance))
            else:
                # Default: inverse distance
                return 1.0 / (1.0 + distance)

        def as_retriever(
            self,
            search_type: Optional[str] = None,
            search_kwargs: Optional[Dict[str, Any]] = None,
            **kwargs: Any,
        ) -> VectorStoreRetriever:
            """
            Return a LangChain retriever for this vector store.

            Args:
                search_type: Type of search (default: "similarity")
                search_kwargs: Keyword arguments for search
                **kwargs: Additional retriever arguments

            Returns:
                VectorStoreRetriever instance
            """
            return VectorStoreRetriever(
                vectorstore=self,
                search_type=search_type or "similarity",
                search_kwargs=search_kwargs or {},
                **kwargs,
            )

        # Async methods for compatibility
        async def aadd_texts(
            self,
            texts: Iterable[str],
            metadatas: Optional[List[dict]] = None,
            ids: Optional[List[str]] = None,
            **kwargs,
        ) -> List[str]:
            """Async version of add_texts with optional pre-computed embeddings."""
            import asyncio

            return await asyncio.to_thread(
                self.add_texts,
                texts,
                metadatas=metadatas,
                ids=ids,
                **kwargs,
            )

        async def aadd_documents(
            self,
            documents: List[Document],
            ids: Optional[List[str]] = None,
            **kwargs,
        ) -> List[str]:
            """Async version of add_documents with optional pre-computed embeddings."""
            import asyncio

            return await asyncio.to_thread(
                self.add_documents, documents, ids=ids, **kwargs
            )

        async def adelete(
            self,
            ids: Optional[List[str]] = None,
            delete_collection: Optional[bool] = None,
            *,
            delete_index: Optional[bool] = None,
        ) -> bool:
            """Async version of delete."""
            import asyncio

            # None means not passed, so passing both names fails even with False.
            delete_collection = bool(
                renamed_argument(
                    "delete_collection",
                    delete_collection,
                    "delete_index",
                    delete_index,
                )
            )
            return await asyncio.to_thread(
                self.delete, ids=ids, delete_collection=delete_collection
            )

        async def asimilarity_search(
            self,
            query: str,
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Document]:
            """Async version of similarity_search."""
            import asyncio

            return await asyncio.to_thread(
                self.similarity_search, query, k, filter, **kwargs
            )

        async def asimilarity_search_with_score(
            self,
            query: str,
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Tuple[Document, float]]:
            """Async version of similarity_search_with_score."""
            import asyncio

            return await asyncio.to_thread(
                self.similarity_search_with_score, query, k, filter, **kwargs
            )

        async def asimilarity_search_by_vector(
            self,
            embedding: List[float],
            k: Optional[int] = None,
            filter: Optional[Dict] = None,
            **kwargs,
        ) -> List[Document]:
            """Async version of similarity_search_by_vector."""
            import asyncio

            return await asyncio.to_thread(
                self.similarity_search_by_vector, embedding, k, filter, **kwargs
            )

        @classmethod
        def from_texts(
            cls,
            texts: List[str],
            embedding: Union[str, Embeddings, SentenceTransformer],
            metadatas: Optional[List[Dict]] = None,
            embeddings: Optional[Union[List[List[float]], np.ndarray]] = None,
            **kwargs,
        ) -> "CyborgVectorStore":
            """
            Create a vector store from a list of texts.

            Args:
                texts: List of texts to add
                embedding: Embedding model
                metadatas: Optional metadata for each text
                embeddings: Optional pre-computed embeddings for each text. If provided,
                    skips embedding generation. Should be a list of vectors or numpy array
                    with shape (num_texts, dimension)
                **kwargs: Additional arguments including:
                    - collection_name: Name for the collection
                    - encryption_key: 32-byte encryption key
                    - index_name, index_key: deprecated names for the two above
                    - api_key: CyborgDB API key
                    - base_url: CyborgDB API URL
                    - ids: Optional IDs for texts
                    - metric: Distance metric
                    - and more...

            Returns:
                CyborgVectorStore instance

            Raises:
                ValueError: If required parameters are missing
            """
            # Extract parameters
            ids = kwargs.pop("ids", None)
            collection_name = renamed_argument(
                "collection_name",
                kwargs.pop("collection_name", None),
                "index_name",
                kwargs.pop("index_name", None),
            )
            if collection_name is None:
                collection_name = "langchain_index"
            encryption_key = renamed_argument(
                "encryption_key",
                kwargs.pop("encryption_key", None),
                "index_key",
                kwargs.pop("index_key", None),
            )
            api_key = kwargs.pop("api_key", None)
            base_url = kwargs.pop("base_url", "http://localhost:8000")

            cls._validate_encryption_key(encryption_key)
            if api_key is None:
                raise ValueError("api_key must be provided for CyborgDB.")

            # Extract optional parameters
            metric = kwargs.pop("metric", "cosine")
            dimension = kwargs.pop("dimension", None)
            verify_ssl = kwargs.pop("verify_ssl", None)

            # If embeddings are provided and dimension is not, infer it
            if embeddings is not None and dimension is None:
                if isinstance(embeddings, np.ndarray):
                    dimension = (
                        embeddings.shape[1]
                        if len(embeddings.shape) > 1
                        else len(embeddings)
                    )
                elif isinstance(embeddings, list) and len(embeddings) > 0:
                    dimension = (
                        len(embeddings[0]) if isinstance(embeddings[0], list) else 1
                    )

            # Create vector store
            store = cls(
                collection_name=collection_name,
                encryption_key=encryption_key,
                api_key=api_key,
                base_url=base_url,
                embedding=embedding,
                dimension=dimension,
                metric=metric,
                verify_ssl=verify_ssl,
            )

            # Add texts if provided
            if texts:
                if embeddings is not None:
                    store.add_texts(texts, metadatas, ids=ids, embeddings=embeddings)
                else:
                    store.add_texts(texts, metadatas, ids=ids)

            if not store.collection.is_trained():
                warnings.warn("Not enough data to train the collection.")

            return store

        @classmethod
        def from_documents(
            cls,
            documents: List[Document],
            embedding: Union[str, Embeddings, SentenceTransformer],
            **kwargs,
        ) -> "CyborgVectorStore":
            """
            Create a vector store from documents.

            Args:
                documents: List of documents to add
                embedding: Embedding model
                **kwargs: Additional arguments including:
                    - embeddings: Optional pre-computed embeddings for each document. If provided,
                      skips embedding generation. Should be a list of vectors or numpy array
                      with shape (num_documents, dimension)
                    - Other arguments (see from_texts)

            Returns:
                CyborgVectorStore instance
            """
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            return cls.from_texts(texts, embedding, metadatas, **kwargs)

    __all__ = ["CyborgVectorStore"]

except ImportError as e:
    # Handle missing dependencies gracefully
    CyborgVectorStore = None
    __all__ = []

    _original_error = str(e)

    def _missing_dependency_error():
        raise ImportError(
            f"To use the LangChain integration with cyborgdb, "
            f"please install the required dependencies: pip install cyborgdb[langchain]\n"
            f"Original error: {_original_error}"
        )

    class _MissingDependency:
        def __init__(self, *args, **kwargs):
            _missing_dependency_error()

        def __getattr__(self, name):
            _missing_dependency_error()

    CyborgVectorStore = _MissingDependency
