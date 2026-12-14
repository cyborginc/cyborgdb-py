"""
AsyncCollection class for CyborgDB

Native asyncio counterpart of :class:`cyborgdb.Collection`, backed by the
httpx transport in ``cyborgdb.openapi_client_async``. ``AsyncEncryptedIndex``
is its deprecated name.
"""

import binascii
import json
from typing import Any, Dict, List, Optional, Sequence, Union

import httpx
import numpy as np
from pydantic import ValidationError as PydanticValidationError

from cyborgdb._deprecation import renamed_argument, warn_deprecated
from cyborgdb.client._apis import ServiceApis
from cyborgdb.client._request_builders import (
    DEFAULT_GET_INCLUDE,
    build_binary_query_request,
    build_binary_upsert_request,
    build_query_metadata_request,
    build_query_request,
    build_upsert_request,
    hybrid_query_kwargs,
    parse_binary_query_response,
    parse_bm25,
    parse_describe_response,
    parse_get_response,
    parse_metadata_schema,
    parse_query_metadata_response,
    parse_query_response,
    request_headers,
    validate_get_include,
)
from cyborgdb.client.encrypted_index import MetadataResult
from cyborgdb.exceptions import (
    ValidationError,
    _ArgumentTypeError,
    safe_cause,
    translate_api_error,
)

try:
    import cyborgdb.openapi_client_async.models as _models
    from cyborgdb.openapi_client_async.api_client import ApiClient
    from cyborgdb.openapi_client_async.exceptions import ApiException
    from cyborgdb.openapi_client_async.models.create_user_request import (
        CreateUserRequest,
    )
    from cyborgdb.openapi_client_async.models.delete_request import DeleteRequest
    from cyborgdb.openapi_client_async.models.get_request import GetRequest
    from cyborgdb.openapi_client_async.models.collection_operation_request import (
        CollectionOperationRequest,
    )
    from cyborgdb.openapi_client_async.models.list_ids_request import ListIDsRequest
    from cyborgdb.openapi_client_async.models.train_request import TrainRequest
    from cyborgdb.openapi_client_async.rest import RESTResponse
except ImportError:
    raise ImportError(
        "Failed to import openapi_client_async. Make sure the OpenAPI client library is properly installed."
    )


# Everything translate_api_error maps onto the public taxonomy; pydantic
# rejections surface as ValidationError (response-side ones are already
# ServiceError via the guarded ApiClient).
_TRANSLATED_ERRORS = (ApiException, httpx.RequestError, PydanticValidationError)


class AsyncCollection:
    """
    Provides async access to an encrypted collection via the REST API.

    This class handles operations on an encrypted collection, including
    adding/updating vectors, searching, and managing its metadata. Every
    method that talks to the service is a coroutine and must be awaited.
    ``AsyncEncryptedIndex`` is the deprecated name of this class.

    Differences from :class:`cyborgdb.Collection`:

    - The describe-backed attributes ``dimension``, ``metric``, ``n_lists``,
      ``metadata_schema`` and ``bm25`` are properties on the sync class but
      **async methods** here, because a property cannot be awaited::

          dim = collection.dimension        # sync
          dim = await collection.dimension()  # async

      They cache exactly as the sync properties do: ``dimension`` is cached
      once non-zero and ``metric`` on first read, while ``n_lists``,
      ``metadata_schema`` and ``bm25`` are fetched on every call.
      ``collection_name`` needs no request and stays a plain property.
    - The collection shares its connection pool with the :class:`AsyncClient`
      that created it. ``close()`` (or leaving an ``async with`` block) closes
      that shared pool, so afterwards neither the collection nor the client
      can make requests. Close the client once when you are done with all of
      its collections; close a collection directly only when it is the last
      user of the client.
    """

    def __init__(
        self,
        collection_name: str,
        encryption_key: Optional[bytes],
        api: ServiceApis,
        api_client: ApiClient,
    ):
        """
        Initialize with API access to a collection.

        Args:
            collection_name: Name of the collection
            encryption_key: Encryption key for the collection. ``None`` for
                KMS-backed collections, whose key the service resolves itself.
            api: The generated per-tag API classes
            api_client: The lower-level API client
        """
        self._collection_name = collection_name
        self._encryption_key = encryption_key
        self._encryption_key_hex = (
            binascii.hexlify(encryption_key).decode("ascii")
            if encryption_key is not None
            else None
        )
        self._api = api
        self._api_client = api_client
        # Lazy-cached describe-derived metadata. `metric` is immutable
        # post-creation. `dimension` is too once set, but an auto-dimension
        # index reports 0 until its first upsert, so 0 is never cached.
        # `n_lists` is fetched fresh on every read because training
        # mutates it (default 1 → trained cluster count).
        self._dimension: Optional[int] = None
        self._metric: Optional[str] = None

    async def close(self) -> None:
        """Close the connection pool shared with the owning ``AsyncClient``."""
        await self._api_client.close()

    async def __aenter__(self) -> "AsyncCollection":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def _describe(self):
        """Fire the describe endpoint with this collection's key (None for
        KMS-backed collections) and refresh the cached immutable fields.
        Raises the raw ``ApiException`` so `AsyncClient.load_collection` can
        translate it with its own context."""
        response = await self._api.collections.describe_collection(
            collection_operation_request=self._cor()
        )
        if response.dimension:
            self._dimension = response.dimension
        self._metric = response.metric
        return response

    async def _describe_translated(self):
        try:
            return await self._describe()
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to describe collection")
            cause = safe_cause(e)
        raise error from cause

    def _request_headers(self) -> Dict[str, str]:
        """Build the request headers for data-path calls. Only includes
        ``X-API-Key`` when one is configured; when the service has auth
        disabled (no ``CYBORGDB_ROOT_API_KEY`` set) the SDK can be
        constructed with no api_key and we must not send an empty
        header (and must not crash indexing into an empty config dict)."""
        return request_headers(self._api_client.configuration.api_key.get("X-API-Key"))

    @property
    def collection_name(self) -> str:
        """The name of the collection."""
        return self._collection_name

    @property
    def index_name(self) -> str:
        """Deprecated: use :attr:`collection_name`."""
        warn_deprecated("index_name", "collection_name")
        return self._collection_name

    async def dimension(self) -> int:
        """Vector dimensionality. `0` if create_collection was called
        without an explicit dimension and the first upsert hasn't
        happened yet; otherwise the real dimension. Cached once
        non-zero."""
        if self._dimension is None:
            return (await self._describe_translated()).dimension
        return self._dimension

    async def metric(self) -> str:
        """Distance metric (`euclidean`, `cosine`, or
        `squared_euclidean`). Cached on first read."""
        if self._metric is None:
            await self._describe_translated()
        return self._metric

    async def n_lists(self) -> int:
        """Number of inverted lists. `1` for an untrained collection; set to
        the trained cluster count after `train()`. Fetched fresh on
        every read so post-training callers see the new value."""
        return (await self._describe_translated()).n_lists

    async def metadata_schema(self) -> Dict[str, Dict[str, bool]]:
        """Per-field metadata indexing policy recorded at create time, as
        `{field: {"filterable": bool, "pattern": bool, "full_text": bool}}`.
        Empty dict when the collection uses the default index-everything posture.
        Immutable, but not cached: an older service omits the field entirely,
        and normalizing that `None` to `{}` here keeps callers from having to.

        `full_text` marks a field routed through the BM25 analyzer (searchable
        by `query`/`query_metadata` with `text=...`); see `bm25` for the
        scorer config.

        Returned as plain dicts — the same shape `create_collection` accepts — so
        generated openapi_client models never leak out of the wrapper."""
        return parse_metadata_schema(
            (await self._describe_translated()).metadata_schema
        )

    async def bm25(self) -> Optional[Dict[str, Any]]:
        """BM25 scorer config the collection reports back, as
        `{"k1": float, "b": float, "analyzer_version": str | None}`, or `None`
        when the collection has no `full_text` field (BM25 is opt-in and derived,
        never flagged). `k1`/`b` are the tuning parameters supplied at create
        time or their defaults; `analyzer_version` identifies the tokenizer /
        stemmer pipeline the corpus was indexed with.

        Returned as a plain dict so generated openapi_client models never leak
        out of the wrapper."""
        return parse_bm25((await self._describe_translated()).bm25)

    async def describe(self) -> Dict[str, Any]:
        """
        Get the collection's configuration and training state in one call.

        Returns:
            The same dict as :meth:`Collection.describe`.

        Raises:
            CyborgDBError: If the collection could not be described.
        """
        return parse_describe_response(await self._describe_translated())

    async def is_trained(self) -> bool:
        """
        Check if the collection has been trained.

        Returns:
            bool: True if the collection is trained, otherwise False.

        Raises:
            CyborgDBError: If the training status could not be retrieved.
        """
        return (await self._describe_translated()).is_trained

    async def delete_collection(self) -> None:
        """
        Delete the collection and all its associated data.

        Warning:
            This action is irreversible.

        Raises:
            CyborgDBError: If the collection could not be deleted.
        """
        try:
            await self._api.collections.delete_collection(
                collection_operation_request=self._cor()
            )
            return
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to delete collection")
            cause = safe_cause(e)
        raise error from cause

    async def delete_index(self) -> None:
        """Deprecated: use :meth:`delete_collection`."""
        warn_deprecated("delete_index()", "delete_collection()")
        await self.delete_collection()

    async def get(
        self, ids: List[str], include: Sequence[str] = DEFAULT_GET_INCLUDE
    ) -> List[Dict[str, Any]]:
        """
        Retrieve and decrypt items associated with the specified IDs.

        Args:
            ids: IDs to retrieve.
            include: Item fields to return besides ``id``. Allowed values are
                ``"vector"``, ``"document"`` and ``"metadata"``; any other value
                is rejected with a ``ValidationError``. Default is all three.
                ``"contents"`` is the deprecated name for ``"document"``.

        Returns:
            A list of dictionaries representing the items with the requested
            fields. IDs will always be included in the returned items. The
            text is under ``document``, and also under the deprecated key
            ``contents``.

        Raises:
            ValidationError: If ``include`` contains an unsupported value.
            CyborgDBError: If the items could not be retrieved or decrypted.
        """
        include = validate_get_include(include)
        try:
            get_request = GetRequest(
                encryption_key=self._key_to_hex(),
                collection_name=self._collection_name,
                ids=ids,
                include=include,
            )
            response = await self._api.vectors.get_vectors(
                get_request=get_request,
                _headers=self._request_headers(),
            )
            return parse_get_response(response, include)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to retrieve items")
            cause = safe_cause(e)
        raise error from cause

    async def train(
        self,
        n_lists: Optional[int] = None,
        batch_size: Optional[int] = None,
        max_iters: Optional[int] = None,
        tolerance: Optional[float] = None,
        max_memory: Optional[int] = None,
    ) -> None:
        """
        Build the collection's index using the specified training configuration.

        Prior to calling this, all queries will be conducted using encrypted exhaustive search.
        After, they will be conducted using encrypted ANN search.

        Args:
            n_lists: Number of inverted lists. Default is auto.
            batch_size: Size of each batch for training. Default is 2048.
            max_iters: Maximum iterations for training. Default is 100.
            tolerance: Convergence tolerance for training. Default is 1e-6.
            max_memory: Maximum memory (MB) used during training. Default is 0
                (no limit).

        Note:
            There must be at least 2 * n_lists vector embeddings in the collection prior to calling
            this function.

        Raises:
            CyborgDBError: If the service rejects the training request.
        """
        try:
            request = TrainRequest(
                encryption_key=self._key_to_hex(),
                collection_name=self._collection_name,
                n_lists=n_lists,
                batch_size=batch_size,
                max_iters=max_iters,
                tolerance=tolerance,
                max_memory=max_memory,
            )

            await self._api.collections.train_collection(train_request=request)
            return
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to train collection")
            cause = safe_cause(e)
        raise error from cause

    async def upsert(
        self,
        arg1: Union[List[Dict[str, Any]], List[str], np.ndarray],
        arg2: Optional[np.ndarray] = None,
    ) -> None:
        """
        Add or update vector embeddings in the collection.

        If an item already exists at the specified ID, it will be overwritten.

        This method can be called in one of two ways:
        1. With a list of dictionaries, each containing 'id', 'vector', and optional 'document'
        and 'metadata'. 'contents' is the deprecated name for 'document'.
        - If the collection was created with an embedding model and 'vector' is not provided,
            'document' will be automatically embedded.
        2. With separate IDs and vectors arrays (automatically uses efficient binary format).

        Args:
            arg1: Either a list of dictionaries or a list/array of IDs.
            arg2: If arg1 is a list of IDs, this should be an array of vector embeddings.

        Raises:
            ValidationError: If the arguments are malformed (wrong types, a missing
                ``id``, or mismatched ID and vector counts). A wrong-type error is
                also a ``TypeError``.
            CyborgDBError: If the service rejects the upsert.
        """
        # Case 2: arg1 is a list of IDs, arg2 is a numpy array -> use binary format
        if arg2 is not None and isinstance(arg2, np.ndarray):
            if not isinstance(arg1, list):
                raise _ArgumentTypeError("arg1 must be a list of IDs")
            ids = [str(id_val) for id_val in arg1]
            await self.upsert_binary(ids, arg2)
            return

        try:
            request = build_upsert_request(
                _models, self._collection_name, self._key_to_hex(), arg1, arg2
            )
            await self._api.vectors.upsert_vectors(
                upsert_request=request,
                _headers=self._request_headers(),
            )
            return

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to upsert items")
            cause = safe_cause(e)
        raise error from cause

    async def upsert_binary(
        self,
        ids: List[str],
        vectors: np.ndarray,
        metadata: Optional[List[Optional[Dict[str, Any]]]] = None,
        documents: Optional[List[Optional[Union[str, bytes]]]] = None,
        *,
        contents: Optional[List[Optional[Union[str, bytes]]]] = None,
    ) -> None:
        """
        Add or update vector embeddings using binary format for efficiency.

        This method is optimized for large batches. Vectors are sent as base64-encoded
        binary data instead of JSON arrays, which can be significantly faster for large datasets.

        Args:
            ids: List of unique identifiers for each vector.
            vectors: NumPy array of shape (n_vectors, dimension) with dtype float32.
            metadata: Optional list of metadata dicts for each vector.
            documents: Optional list of documents (text) for each vector.
            contents: Deprecated name for ``documents``.

        Raises:
            ValidationError: If ``vectors`` is not a 2D numpy array (a wrong type
                is also a ``TypeError``), if ``vectors``, ``metadata`` or
                ``documents`` don't match ``ids`` in length, or if both
                ``documents`` and ``contents`` are passed.
            CyborgDBError: If the service rejects the upsert.
        """
        documents = renamed_argument("documents", documents, "contents", contents)
        try:
            request = build_binary_upsert_request(
                _models,
                self._collection_name,
                self._key_to_hex(),
                ids,
                vectors,
                metadata,
                documents,
            )
            await self._api.vectors.upsert_vectors_binary(
                binary_upsert_request=request,
                _headers=self._request_headers(),
            )
            return
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to upsert items (binary)")
            cause = safe_cause(e)
        raise error from cause

    async def delete(self, ids: List[str]) -> None:
        """
        Delete the specified encrypted items stored in the collection.

        Removes all associated fields (vector, document, metadata) for the given IDs.

        Warning:
            This action is irreversible.

        Args:
            ids: IDs to delete.

        Raises:
            CyborgDBError: If the items could not be deleted.
        """
        try:
            delete_request = DeleteRequest(
                encryption_key=self._key_to_hex(),
                collection_name=self._collection_name,
                ids=ids,
            )
            await self._api.vectors.delete_vectors(delete_request=delete_request)
            return
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to delete items")
            cause = safe_cause(e)
        raise error from cause

    async def query(
        self,
        query_vectors: Optional[
            Union[np.ndarray, List[List[float]], List[float]]
        ] = None,
        query_document: Optional[str] = None,
        top_k: Optional[int] = None,
        n_probes: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
        greedy: Optional[bool] = None,
        rerank_mult: Optional[int] = None,
        text: Optional[str] = None,
        text_fields: Optional[List[str]] = None,
        text_field_weights: Optional[List[float]] = None,
        require_all_terms: Optional[bool] = None,
        alpha: Optional[float] = None,
        rrf_k: Optional[float] = None,
        window_mult: Optional[int] = None,
        *,
        query_contents: Optional[str] = None,
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """
        Retrieve the nearest neighbors for given query vectors.
        Supports both single vector (1D) and batched vectors (2D).

        For batch queries with 2D numpy arrays, automatically uses efficient
        binary format for faster transfer.

        Passing ``text`` turns this into a hybrid (BM25 + vector) query against
        a collection with at least one ``full_text`` field; a query vector is still
        required. Hybrid results carry a fused ``score`` (larger = more
        relevant) instead of ``distance``. The ``text_*``, ``require_all_terms``,
        ``alpha``, ``rrf_k`` and ``window_mult`` arguments tune the text leg and
        its fusion with the vector leg.

        Args:
            query_vectors: A single query vector (1D list or array) or a batch
                (2D list or array). NumPy input is sent in binary format via
                :meth:`query_binary`. May be omitted when ``query_document`` is
                given.
            query_document: Text to embed with the collection's embedding
                model and query with, instead of ``query_vectors``.
            top_k: Number of nearest neighbors to return for each query.
            n_probes: Number of lists to probe during the query.
            filters: Dictionary specifying metadata filters.
            include: Result fields to return besides ``id``. Allowed values are
                ``"distance"`` and ``"metadata"``; any other value is rejected
                with a ``ValidationError``. Omitted means every field the
                service returns. Hybrid ``score`` is always returned.
            greedy: Whether to use greedy search.
            rerank_mult: Multiplier for stage 1 retrieval in reranking indexes.
            text: Query text for the BM25 leg. Omitted/empty leaves the query
                text-free (pure vector search).
            text_fields: ``full_text`` fields the text leg searches; omitted
                means all of them. Naming a non-full-text field raises.
            text_field_weights: Per-field weights on the summed per-field BM25
                scores, parallel to the searched fields. Omitted means 1.0 each.
            require_all_terms: Require every query term to match (AND) instead
                of any (OR, the default).
            alpha: Leg blend in ``[0, 1]``: 0 = pure BM25, 1 = pure vector;
                omitted means 0.5.
            rrf_k: RRF rank-smoothing constant (> 0; omitted means 60).
            window_mult: Per-leg candidate depth as a multiple of ``top_k``
                (>= 1; omitted means 3).
            query_contents: Deprecated name for ``query_document``.

        Returns:
            For a single query: List of result dictionaries.
            For a batch query: List of lists of result dictionaries, one list
            per query vector.

        Raises:
            ValidationError: If ``query_vectors`` is malformed, ``include``
                contains an unsupported value, both ``query_document`` and
                ``query_contents`` are passed, or the service rejects a
                parameter.
            CyborgDBError: If the service rejects the query.
        """
        query_document = renamed_argument(
            "query_document", query_document, "query_contents", query_contents
        )
        hybrid_kwargs = hybrid_query_kwargs(
            text,
            text_fields,
            text_field_weights,
            require_all_terms,
            alpha,
            rrf_k,
            window_mult,
        )
        try:
            if isinstance(query_vectors, np.ndarray):
                if query_vectors.ndim == 1 or query_vectors.ndim == 2:
                    # NumPy arrays (1D or 2D) -> use binary format for efficiency
                    return await self.query_binary(
                        query_vectors=query_vectors,
                        top_k=top_k,
                        n_probes=n_probes,
                        filters=filters,
                        include=include,
                        greedy=greedy,
                        rerank_mult=rerank_mult,
                        **hybrid_kwargs,
                    )
                raise ValidationError(
                    "Expected 1D or 2D NumPy array for `query_vectors`."
                )

            request, single_query = build_query_request(
                _models,
                self._collection_name,
                self._key_to_hex(),
                query_vectors,
                query_document,
                top_k,
                n_probes,
                filters,
                include,
                greedy,
                rerank_mult,
                hybrid_kwargs,
            )

            raw_response = (
                await self._api.vectors.query_vectors_without_preload_content(
                    query_request=request,
                    _headers=self._request_headers(),
                )
            )
            body = await raw_response.aread()

            # _without_preload_content skips status validation, so surface
            # 4xx/5xx (e.g. an RBAC 403) instead of parsing the error body.
            if not 200 <= raw_response.status_code <= 299:
                raise ApiException.from_response(
                    http_resp=RESTResponse(raw_response),
                    body=body.decode("utf-8"),
                    data=None,
                )

            response_json = json.loads(body.decode("utf-8"))
            return parse_query_response(response_json, include, single_query)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Query failed")
            cause = safe_cause(e)
        raise error from cause

    async def query_binary(
        self,
        query_vectors: np.ndarray,
        top_k: Optional[int] = None,
        n_probes: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None,
        greedy: Optional[bool] = None,
        rerank_mult: Optional[int] = None,
        text: Optional[str] = None,
        text_fields: Optional[List[str]] = None,
        text_field_weights: Optional[List[float]] = None,
        require_all_terms: Optional[bool] = None,
        alpha: Optional[float] = None,
        rrf_k: Optional[float] = None,
        window_mult: Optional[int] = None,
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """
        Retrieve the nearest neighbors for given query vectors using binary format.

        This method is optimized for large batch queries. Query vectors are sent as
        base64-encoded binary data instead of JSON arrays, which is more efficient.

        Args:
            query_vectors: NumPy array of shape (dimension,) for single query or
                (n_queries, dimension) for batch queries, with dtype float32.
            top_k: Number of nearest neighbors to return for each query.
            n_probes: Number of lists to probe during the query.
            filters: Dictionary specifying metadata filters.
            include: Result fields to return besides ``id``. Allowed values are
                ``"distance"`` and ``"metadata"``; any other value is rejected
                with a ``ValidationError``. Omitted means every field the
                service returns. Hybrid ``score`` is always returned.
            greedy: Whether to use greedy search.
            rerank_mult: Multiplier for stage 1 retrieval in reranking indexes.
            text: Query text for a BM25 leg (hybrid search). See
                :meth:`query` for the text-leg / fusion knobs below.
            text_fields: ``full_text`` fields the text leg searches.
            text_field_weights: Per-field weights, parallel to the searched fields.
            require_all_terms: Require every query term to match (AND vs OR).
            alpha: Leg blend in ``[0, 1]`` (0 = BM25, 1 = vector; default 0.5).
            rrf_k: RRF rank-smoothing constant (> 0; default 60).
            window_mult: Per-leg candidate depth as a multiple of ``top_k``.

        Returns:
            For single query (1D input): List of result dictionaries.
            For batch query (2D input): List of lists of result dictionaries, one list per query vector.

        Raises:
            ValidationError: If ``query_vectors`` is not a 1D or 2D numpy array
                (a wrong type is also a ``TypeError``), ``include`` contains an
                unsupported value, or the service rejects a parameter.
            CyborgDBError: If the service rejects the query.
        """
        try:
            request, is_single_query = build_binary_query_request(
                _models,
                self._collection_name,
                self._key_to_hex(),
                query_vectors,
                top_k,
                n_probes,
                filters,
                include,
                greedy,
                rerank_mult,
                hybrid_query_kwargs(
                    text,
                    text_fields,
                    text_field_weights,
                    require_all_terms,
                    alpha,
                    rrf_k,
                    window_mult,
                ),
            )
            response = await self._api.vectors.query_vectors_binary(
                binary_query_request=request,
                _headers=self._request_headers(),
            )
            return parse_binary_query_response(response, is_single_query)

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to query (binary)")
            cause = safe_cause(e)
        raise error from cause

    async def query_metadata(
        self,
        filters: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        order_by: Optional[Union[str, Dict[str, int]]] = None,
        ascending: bool = True,
        text: Optional[str] = None,
        text_fields: Optional[List[str]] = None,
        text_field_weights: Optional[List[float]] = None,
        require_all_terms: Optional[bool] = None,
    ) -> List[MetadataResult]:
        """
        Find items by metadata alone — no query vector, no distances.

        Resolves ``filters`` entirely against the encrypted metadata index and
        returns the matching items as :class:`MetadataResult` rows (``{"id"}``,
        matching core's ``list[MetadataResult]``). Works on untrained collections.

        Unlike :meth:`query`, there is no post-filter stage to fall back on, so
        the collection's ``metadata_schema`` is enforced rather than advisory:
        ``$regex``/``$contains`` require a ``pattern`` field, and a field
        declared ``filterable=False`` cannot be filtered on at all. Both raise
        ``ValidationError``. Use :meth:`query` with a vector for those.

        Passing ``text`` adds a BM25 full-text leg (requires a collection with
        at least one ``full_text`` field). Results are then ranked by relevance
        and each row also carries a ``score`` (``{"id", "score"}``, descending
        score); ``filters`` given alongside acts as a pre-filter and
        ``order_by`` is not supported with ``text``.

        Args:
            filters: Metadata filters; ``None``/empty matches everything.
            top_k: Cap on results returned, applied AFTER ``order_by``.
                ``None`` returns every match.
            order_by: Field to sort matches by, either a name or a MongoDB-style
                single-field dict (``{"views": -1}``, which also sets the
                direction). Unordered when omitted. Not supported with ``text``.
            ascending: Sort direction, when ``order_by`` is a plain field name.
            text: Query text for the BM25 leg. Omitted/empty keeps this a
                filter-only query returning ``{"id"}`` rows (no score).
            text_fields: ``full_text`` fields the text leg searches; omitted
                means all of them. Naming a non-full-text field raises.
            text_field_weights: Per-field weights on the summed per-field BM25
                scores, parallel to the searched fields. Omitted means 1.0 each.
            require_all_terms: Require every query term to match (AND) instead
                of any (OR, the default).

        Returns:
            A list of ``{"id"}`` dicts (``list[MetadataResult]``, matching
            core). Without ``text``: ordered when ``order_by`` was given, no
            ``score`` key. With ``text``: each row also carries ``score``,
            ranked by descending BM25 score.

        Raises:
            ValidationError: If the filter cannot be resolved from the metadata
                index, or ``order_by`` is malformed.
        """
        try:
            request = build_query_metadata_request(
                _models,
                self._collection_name,
                self._key_to_hex(),
                filters,
                top_k,
                order_by,
                ascending,
                text,
                text_fields,
                text_field_weights,
                require_all_terms,
            )
            response = await self._api.vectors.query_metadata(
                query_metadata_request=request
            )
            return parse_query_metadata_response(response, text)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to query metadata")
            cause = safe_cause(e)
        raise error from cause

    async def list_ids(self) -> List[str]:
        """
        List all item IDs in the collection.

        Returns:
            List of item IDs.
        """
        try:
            list_ids_request = ListIDsRequest(
                encryption_key=self._key_to_hex(),
                collection_name=self._collection_name,
            )
            response = await self._api.vectors.list_ids(
                list_ids_request=list_ids_request
            )

            return response.ids
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list item IDs")
            cause = safe_cause(e)
        raise error from cause

    async def get_num_vectors(self) -> int:
        """
        Get the number of items stored in the collection.

        Returns:
            The item count. Overwriting an existing ID doesn't change it.

        Raises:
            CyborgDBError: If the count could not be retrieved.
        """
        try:
            response = await self._api.vectors.num_vectors(
                collection_operation_request=self._cor()
            )
            return response.result
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get the number of vectors")
            cause = safe_cause(e)
        raise error from cause

    async def is_training(self) -> bool:
        """
        Whether the collection is being trained or is queued for training.

        Returns:
            True if the service is training the collection or has queued it.
        """
        try:
            response = await self._api.collections.get_training_status()

            if self._collection_name in response.training_collections:
                return True

            return False

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get collection training status")
            cause = safe_cause(e)
        raise error from cause

    # RBAC — user management (root API key required). See Collection for
    # the model: a user is scoped to this collection, and the wrapped keys that
    # exist for them *are* their permission set.

    async def create_user(self, permissions: List[str]) -> Dict[str, str]:
        """Mint a user API key scoped to this collection.

        Args:
            permissions: Non-empty subset of ``{"read", "write"}``. The
                grant is enforced cryptographically by the service, not by
                a checked policy field.

        Returns:
            ``{"user_id": "<hex>", "api_key": "cdbk_..."}``. The ``api_key``
            is returned **exactly once** and is never stored by the
            service — capture it now, it cannot be recovered. Hand it to
            the user; they authenticate by passing it as ``api_key`` to
            ``AsyncClient`` and need no encryption key of their own.

        Raises:
            AuthenticationError: If the client is not using the root key.
            ValidationError: If ``permissions`` is invalid.
        """
        # Collections with an SDK-supplied key: the service needs the key to
        # unwrap the root DEK and re-wrap it under the new user's key. It
        # travels in the X-Encryption-Key header, as for list_users and
        # delete_user. KMS-backed collections resolve it server-side, so the
        # header is omitted (None).
        request = CreateUserRequest(permissions=permissions)
        try:
            response = await self._api.users.create_user(
                collection_name=self._collection_name,
                create_user_request=request,
                x_encryption_key=self._encryption_key_hex,
            )
            return {"user_id": response.user_id, "api_key": response.api_key}
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to create user")
            cause = safe_cause(e)
        raise error from cause

    async def list_users(self) -> List[Dict[str, Any]]:
        """List the users provisioned for this collection.

        Returns:
            A list of ``{"user_id": "<hex>", "permissions": [...]}`` dicts.
            Permissions are derived from which wrapped keys exist for each
            user (the cryptographic source of truth), not a stored field.

        Raises:
            AuthenticationError: If the client is not using the root key.
            CyborgDBError: If the users could not be listed for another reason.
        """
        try:
            response = await self._api.users.list_users(
                collection_name=self._collection_name,
                x_encryption_key=self._encryption_key_hex,
            )
            return [
                {"user_id": u.user_id, "permissions": u.permissions}
                for u in response.users
            ]
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list users")
            cause = safe_cause(e)
        raise error from cause

    async def delete_user(self, user_id: str) -> None:
        """Revoke a user, erasing their wrapped keys for this collection.

        After this returns, the user's API key is rejected on the next
        request — the service can no longer unwrap any key for them.

        Args:
            user_id: The hex ``user_id`` returned by ``create_user`` (also
                surfaced by ``list_users``).

        Raises:
            CyborgDBError: If the user could not be deleted.
        """
        try:
            await self._api.users.delete_user(
                collection_name=self._collection_name,
                user_id=user_id,
                x_encryption_key=self._encryption_key_hex,
            )
            return
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to delete user")
            cause = safe_cause(e)
        raise error from cause

    def _key_to_hex(self) -> Optional[str]:
        """Hex-encoded key for API calls, or ``None`` for KMS-backed
        collections. Computed once in ``__init__`` since the key never changes."""
        return self._encryption_key_hex

    def _cor(self) -> CollectionOperationRequest:
        """Build the name+key request used by describe/delete-style endpoints."""
        return CollectionOperationRequest(
            encryption_key=self._key_to_hex(), collection_name=self._collection_name
        )


def __getattr__(name: str):
    # AsyncEncryptedIndex is the deprecated name of AsyncCollection.
    if name == "AsyncEncryptedIndex":
        warn_deprecated("AsyncEncryptedIndex", "AsyncCollection")
        return AsyncCollection
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
