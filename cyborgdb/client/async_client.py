"""
CyborgDB async REST Client

Native asyncio counterpart of :class:`cyborgdb.Client`, backed by the httpx
transport in ``cyborgdb.openapi_client_async``.
"""

import logging
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError as PydanticValidationError

try:
    import cyborgdb.openapi_client_async.api as _api_module
    from cyborgdb.openapi_client_async.api_client import ApiClient, Configuration
    from cyborgdb.openapi_client_async.exceptions import ApiException
    from cyborgdb.openapi_client_async.models import CreateCollectionRequest
except ImportError:
    raise ImportError(
        "Failed to import openapi_client_async. Make sure the OpenAPI client library is properly installed."
    )

from cyborgdb.client._request_builders import (
    apply_full_text_implication,
    parse_embedding_models,
    parse_training_status,
    request_headers,
    validate_bm25_params,
    validate_encryption_key,
)
from cyborgdb._deprecation import (
    deprecated_module_getattr,
    legacy_create_request,
    renamed_argument,
    warn_deprecated,
)
from cyborgdb.client._apis import ServiceApis
from cyborgdb.client._response_guard import ResponseValidationGuard
from cyborgdb.client.async_encrypted_index import AsyncCollection
from cyborgdb.client.client import Client
from cyborgdb.exceptions import (
    CyborgDBError,
    ValidationError,
    safe_cause,
    translate_api_error,
)

logger = logging.getLogger(__name__)

_CreateIndexRequest = legacy_create_request(CreateCollectionRequest)

__all__ = [
    "AsyncClient",
    "AsyncCollection",
]


# Deprecated names still importable from this module, and what replaced them.
__getattr__ = deprecated_module_getattr(
    __name__,
    {
        "AsyncEncryptedIndex": ("AsyncCollection", AsyncCollection),
        "CreateIndexRequest": ("CreateCollectionRequest", _CreateIndexRequest),
    },
)


# Everything translate_api_error maps onto the public taxonomy; pydantic
# rejections surface as ValidationError (response-side ones are already
# ServiceError via the guarded ApiClient).
_TRANSLATED_ERRORS = (ApiException, httpx.RequestError, PydanticValidationError)


class _GuardedApiClient(ResponseValidationGuard, ApiClient):
    """The generated client, with malformed 2xx bodies raised as ServiceError."""


class AsyncClient:
    """
    Async client for interacting with CyborgDB via REST API.

    This class provides coroutine methods for creating, loading, and managing
    encrypted collections; it is the asyncio counterpart of
    :class:`cyborgdb.Client` and accepts the same constructor arguments. The
    collection handles it returns are :class:`AsyncCollection` instances.

    The client owns an httpx connection pool. Close it with ``await
    client.close()`` or use the client as an async context manager::

        async with AsyncClient("http://localhost:8000", api_key=key) as client:
            collection = await client.load_collection("my-collection", key)
            results = await collection.query(query_vectors=vector, top_k=5)

    The ``api_key`` passed at construction is sent as the ``X-API-Key`` header
    on every request and may be any of three kinds, depending on how the
    service is deployed:

    - **Single service key** — the default; the one ``CYBORGDB_API_KEY`` the
      service was started with. Full access, no RBAC.
    - **Root key** — when the service runs with ``CYBORGDB_ROOT_API_KEY`` set,
      RBAC is on. A client using the root key has admin access and can mint
      per-user keys via :meth:`AsyncCollection.create_user`.
    - **User key** (``cdbk_...``) — minted by ``create_user`` and scoped to one
      collection with ``read`` / ``write`` permissions enforced
      cryptographically. A user client calls ``load_collection(name)`` with
      **no** ``encryption_key`` (the service resolves it), then performs the
      data operations its permissions allow. User keys work only against
      KMS-backed collections (the service must be able to resolve the key
      server-side); a collection created with ``encryption_key`` has no
      server-side key to resolve for a user.
    """

    def __init__(self, base_url, api_key: Optional[str] = None, verify_ssl=None):
        self.config = Configuration()
        self.config.host = base_url

        # Configure SSL verification
        if base_url.startswith("http://"):
            if verify_ssl is True:
                logger.warning(
                    "verify_ssl=True has no effect on http:// URLs (no TLS to negotiate); ignored."
                )
            self.config.verify_ssl = False
        elif verify_ssl is None:
            parsed = urlparse(base_url)
            if parsed.hostname in {"localhost", "127.0.0.1", "::1"}:
                self.config.verify_ssl = False
                logger.warning(
                    "SSL verification auto-disabled for %r (loopback host detected; development mode). "
                    "Not recommended for production.",
                    parsed.hostname,
                )
            else:
                self.config.verify_ssl = True
        else:
            self.config.verify_ssl = verify_ssl
            if not verify_ssl:
                logger.warning(
                    "SSL verification is disabled. Not recommended for production."
                )

        if api_key:
            self.config.api_key = {"X-API-Key": api_key}

        # Construction opens no connections: the generated client creates its
        # httpx pool lazily on the first request, inside the running loop.
        try:
            self.api_client = _GuardedApiClient(self.config)
            self.api = ServiceApis(_api_module, self.api_client)

            if api_key:
                self.api_client.default_headers["X-API-Key"] = api_key

        except Exception as e:
            raise CyborgDBError(f"Failed to initialize client: {e}") from e

    async def close(self) -> None:
        """Close the underlying connection pool.

        Collections obtained from this client share the pool and stop working once
        it is closed.
        """
        await self.api_client.close()

    async def __aenter__(self) -> "AsyncClient":
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    def _request_headers(self) -> Dict[str, str]:
        """Build the request headers for data-path calls. Only includes
        ``X-API-Key`` when one is configured; when the service has auth
        disabled (no ``CYBORGDB_ROOT_API_KEY`` set) the SDK can be
        constructed with no api_key and we must not send an empty
        header (and must not crash indexing into an empty config dict)."""
        return request_headers(self.config.api_key.get("X-API-Key"))

    generate_key = staticmethod(Client.generate_key)

    async def list_collections(self) -> List[str]:
        """
        Get the names of all collections accessible via the client.

        Returns:
            A list of collection names.

        Raises:
            CyborgDBError: If the list of collections could not be retrieved.
        """
        try:
            response = await self.api.collections.list_collections()
            return response.collections
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list collections")
            cause = safe_cause(e)
        raise error from cause

    async def list_indexes(self) -> List[str]:
        """Deprecated: use :meth:`list_collections`."""
        warn_deprecated("list_indexes()", "list_collections()")
        return await self.list_collections()

    async def create_collection(
        self,
        collection_name: str,
        encryption_key: Optional[bytes] = None,
        kms_name: Optional[str] = None,
        dimension: Optional[int] = None,
        embedding_model: Optional[str] = None,
        metric: Optional[str] = None,
        storage_precision: Optional[
            Literal["float32", "float16", "tq12", "tq8", "tq6", "tq4"]
        ] = None,
        metadata_schema: Optional[Dict[str, Dict[str, bool]]] = None,
        text_fields: Optional[List[str]] = None,
        bm25_k1: Optional[float] = None,
        bm25_b: Optional[float] = None,
        *,
        index_key: Optional[bytes] = None,
    ) -> AsyncCollection:
        """
        Create and return a new encrypted collection (a DiskIVF index).

        Takes the same arguments as :meth:`Client.create_collection`, which
        describes them. ``index_key`` is the deprecated name for
        ``encryption_key``; passing both is a ``ValidationError``.
        """
        encryption_key = renamed_argument(
            "encryption_key", encryption_key, "index_key", index_key
        )
        if encryption_key is None and kms_name is None:
            raise ValidationError(
                "create_collection requires exactly one of encryption_key or kms_name"
            )

        if encryption_key is not None:
            validate_encryption_key(encryption_key)

        validate_bm25_params(bm25_k1, bm25_b)

        try:
            # Build the handle first (no network I/O); it owns the single
            # hex encoding of the key, which we reuse for the request below.
            collection = AsyncCollection(
                collection_name=collection_name,
                encryption_key=encryption_key,
                api=self.api,
                api_client=self.api_client,
            )

            request = CreateCollectionRequest(
                collection_name=collection_name,
                encryption_key=collection._key_to_hex(),
                kms_name=kms_name,
                dimension=dimension,
                embedding_model=embedding_model,
                metric=metric,
                storage_precision=storage_precision,
                metadata_schema=apply_full_text_implication(metadata_schema),
                text_fields=text_fields,
                bm25_k1=bm25_k1,
                bm25_b=bm25_b,
            )

            await self.api.collections.create_collection(
                create_collection_request=request,
                _headers=self._request_headers(),
            )

            return collection

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to create collection")
            cause = safe_cause(e)
        raise error from cause

    async def create_index(
        self,
        index_name: str,
        index_key: Optional[bytes] = None,
        kms_name: Optional[str] = None,
        dimension: Optional[int] = None,
        embedding_model: Optional[str] = None,
        metric: Optional[str] = None,
        storage_precision: Optional[
            Literal["float32", "float16", "tq12", "tq8", "tq6", "tq4"]
        ] = None,
        metadata_schema: Optional[Dict[str, Dict[str, bool]]] = None,
        text_fields: Optional[List[str]] = None,
        bm25_k1: Optional[float] = None,
        bm25_b: Optional[float] = None,
    ) -> AsyncCollection:
        """Deprecated: use :meth:`create_collection`, which takes the same
        arguments with ``collection_name`` and ``encryption_key`` in place of
        ``index_name`` and ``index_key``."""
        warn_deprecated("create_index()", "create_collection()")
        return await self.create_collection(
            index_name,
            index_key,
            kms_name=kms_name,
            dimension=dimension,
            embedding_model=embedding_model,
            metric=metric,
            storage_precision=storage_precision,
            metadata_schema=metadata_schema,
            text_fields=text_fields,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )

    async def load_collection(
        self,
        collection_name: str,
        encryption_key: Optional[bytes] = None,
        *,
        index_key: Optional[bytes] = None,
    ) -> AsyncCollection:
        """
        Load an existing encrypted collection by name.

        ``encryption_key`` is required for a collection created with one (the
        SDK owns the key). For a KMS-backed collection the service resolves
        the key itself, so ``encryption_key`` can be omitted.

        ``index_key`` is the deprecated name for ``encryption_key``; passing
        both is a ``ValidationError``.
        """
        encryption_key = renamed_argument(
            "encryption_key", encryption_key, "index_key", index_key
        )
        if encryption_key is not None:
            validate_encryption_key(encryption_key)

        try:
            collection = AsyncCollection(
                collection_name=collection_name,
                encryption_key=encryption_key,
                api=self.api,
                api_client=self.api_client,
            )

            # Probe the describe endpoint so a missing/inaccessible collection
            # raises here instead of silently returning a phantom handle.
            # The probe also primes the handle's metadata cache.
            await collection._describe()

            return collection

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(
                e, f"Failed to load collection '{collection_name}'"
            )
            cause = safe_cause(e)
        raise error from cause

    async def load_index(
        self, index_name: str, index_key: Optional[bytes] = None
    ) -> AsyncCollection:
        """Deprecated: use :meth:`load_collection`, which takes
        ``collection_name`` and ``encryption_key`` in place of ``index_name``
        and ``index_key``."""
        warn_deprecated("load_index()", "load_collection()")
        return await self.load_collection(index_name, index_key)

    async def get_health(self) -> Dict[str, str]:
        """
        Get the health status of the CyborgDB instance.

        Returns:
            A dictionary containing health status information.

        Raises:
            CyborgDBError: If the health status could not be retrieved.
        """
        try:
            return await self.api.service.health_check()
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get health status")
            cause = safe_cause(e)
        raise error from cause

    async def get_training_status(self) -> Dict[str, Any]:
        """
        Get the service's training queue.

        Returns:
            A dict with ``training_collections`` (the collections being
            trained or queued for training), ``queued_collections`` (those
            still waiting), ``currently_training`` (the collection training
            now, or ``""``) and ``worker_running``. ``training_indexes`` and
            ``queued_indexes`` repeat the two lists under their deprecated
            names.

        Raises:
            CyborgDBError: If the training status could not be retrieved.
        """
        try:
            response = await self.api.collections.get_training_status()
            return parse_training_status(response)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get training status")
            cause = safe_cause(e)
        raise error from cause

    async def list_embedding_models(self) -> List[Dict[str, Any]]:
        """
        List the embedding models ``create_collection(embedding_model=...)``
        accepts.

        Nothing is downloaded; this reads the service's model table.

        Returns:
            One dict per model, with ``name`` (the canonical id; the bare name
            without the organization prefix is accepted too, in any case),
            ``revision`` (the pinned upstream revision of its weights),
            ``dimension`` (the vector dimension the model produces),
            ``max_seq_length`` (longer inputs are truncated) and ``normalize``
            (whether its vectors are unit length).

        Raises:
            CyborgDBError: If the model list could not be retrieved.
        """
        try:
            response = await self.api.service.list_embedding_models()
            return parse_embedding_models(response)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list embedding models")
            cause = safe_cause(e)
        raise error from cause
