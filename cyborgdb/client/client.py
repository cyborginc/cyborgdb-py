"""
CyborgDB REST Client

This module provides a Python client for interacting with the CyborgDB REST API.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse
import secrets
import logging
from pydantic import ValidationError as PydanticValidationError

# Import the OpenAPI generated client
try:
    import cyborgdb.openapi_client.api as _api_module
    from cyborgdb.openapi_client.api_client import ApiClient, Configuration
    from cyborgdb.openapi_client.exceptions import ApiException
    from cyborgdb.openapi_client.models import CreateCollectionRequest
except ImportError:
    raise ImportError(
        "Failed to import openapi_client. Make sure the OpenAPI client library is properly installed."
    )

import urllib3
import urllib3.exceptions

from cyborgdb.client._request_builders import (
    apply_full_text_implication,
    parse_embedding_models,
    parse_training_status,
    request_headers,
    validate_bm25_params,
    validate_encryption_key,
)
from cyborgdb._deprecation import renamed_argument, warn_deprecated
from cyborgdb.client._apis import ServiceApis
from cyborgdb.client._response_guard import ResponseValidationGuard
from cyborgdb.client.encrypted_index import Collection
from cyborgdb.exceptions import (
    CyborgDBError,
    ValidationError,
    safe_cause,
    translate_api_error,
)

logger = logging.getLogger(__name__)

# Everything translate_api_error maps onto the public taxonomy; pydantic
# rejections surface as ValidationError (response-side ones are already
# ServiceError via the guarded ApiClient).
_TRANSLATED_ERRORS = (
    ApiException,
    urllib3.exceptions.HTTPError,
    PydanticValidationError,
)


class _GuardedApiClient(ResponseValidationGuard, ApiClient):
    """The generated client, with malformed 2xx bodies raised as ServiceError."""


__all__ = [
    "Client",
    "Collection",
]


def _legacy_create_fields(data: Dict[str, Any]) -> Dict[str, Any]:
    """``index_name`` / ``index_key`` moved to ``collection_name`` /
    ``encryption_key``: warns, and both names at once is a ValidationError."""
    data = dict(data)
    for old, new in (
        ("index_name", "collection_name"),
        ("index_key", "encryption_key"),
    ):
        if old in data:
            data[new] = renamed_argument(
                new, data.get(new), old, data.pop(old), stacklevel=5
            )
    return data


class _CreateIndexRequest(CreateCollectionRequest):
    """``CreateCollectionRequest`` that also takes the pre-v0.19 field names,
    both when constructed and through ``from_dict``."""

    def __init__(self, **data: Any) -> None:
        super().__init__(**_legacy_create_fields(data))

    @classmethod
    def from_dict(cls, obj: Optional[Dict[str, Any]]):
        if isinstance(obj, dict):
            obj = _legacy_create_fields(obj)
        return super().from_dict(obj)


# Deprecated names still importable from this module, and what replaced them.
_DEPRECATED_NAMES = {
    "EncryptedIndex": ("Collection", Collection),
    "CreateIndexRequest": ("CreateCollectionRequest", _CreateIndexRequest),
}


def __getattr__(name: str):
    if name in _DEPRECATED_NAMES:
        new_name, value = _DEPRECATED_NAMES[name]
        warn_deprecated(name, new_name)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Client:
    """
    Client for interacting with CyborgDB via REST API.

    This class provides methods for creating, loading, and managing encrypted
    collections.

    The ``api_key`` passed at construction is sent as the ``X-API-Key`` header
    on every request and may be any of three kinds, depending on how the
    service is deployed:

    - **Single service key** — the default; the one ``CYBORGDB_API_KEY`` the
      service was started with. Full access, no RBAC.
    - **Root key** — when the service runs with ``CYBORGDB_ROOT_API_KEY`` set,
      RBAC is on. A client using the root key has admin access and can mint
      per-user keys via :meth:`Collection.create_user`.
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
        # Set up the OpenAPI client configuration
        self.config = Configuration()
        self.config.host = base_url
        # Replays a request once when a pooled keep-alive connection was closed
        # by the server while idle; urllib3 won't retry POSTs on its own.
        # respect_retry_after_header=False: otherwise urllib3 treats a 413/429/503
        # carrying Retry-After as retryable, exhausts status=0 and raises
        # MaxRetryError, discarding the response the caller needs.
        # redirect=False: urllib3 only strips Authorization/Cookie on a
        # cross-host redirect, so following one would forward X-API-Key,
        # X-Encryption-Key and any encryption_key body; httpx (async) doesn't follow either.
        self.config.retries = urllib3.util.Retry(
            total=1,
            allowed_methods=None,
            status=0,
            redirect=False,
            respect_retry_after_header=False,
        )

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
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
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
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                logger.warning(
                    "SSL verification is disabled. Not recommended for production."
                )

        # Add authentication if provided
        if api_key:
            self.config.api_key = {"X-API-Key": api_key}

        # Create the API client
        try:
            self.api_client = _GuardedApiClient(self.config)
            self.api = ServiceApis(_api_module, self.api_client)

            # If API key was provided, also set it directly in default headers
            if api_key:
                self.api_client.default_headers["X-API-Key"] = api_key

        except Exception as e:
            raise CyborgDBError(f"Failed to initialize client: {e}") from e

    def _request_headers(self) -> Dict[str, str]:
        """Build the request headers for data-path calls. Only includes
        ``X-API-Key`` when one is configured; when the service has auth
        disabled (no ``CYBORGDB_ROOT_API_KEY`` set) the SDK can be
        constructed with no api_key and we must not send an empty
        header (and must not crash indexing into an empty config dict)."""
        return request_headers(self.config.api_key.get("X-API-Key"))

    @staticmethod
    def generate_key(save: bool = False) -> bytes:
        """
        Generate a secure 32-byte encryption key for a CyborgDB collection.

        Args:
            save (bool): If True, save the key to a file in the user's home directory
                         for reuse. Not recommended for production use.
        Returns:
            bytes: A cryptographically secure 32-byte key.
        """
        if not save:
            return secrets.token_bytes(32)

        # The file keeps its pre-v0.19 name so keys saved earlier still load.
        key_path = Path.home() / ".cyborgdb" / "index_key"
        key_path.parent.mkdir(parents=True, exist_ok=True)

        if key_path.exists():
            if key_path.stat().st_size == 32:
                logger.warning(
                    f"Loading existing encryption key from '{key_path}'.\nSaving keys is not recommended for production use."
                )
                return key_path.read_bytes()

        key = secrets.token_bytes(32)
        key_path.write_bytes(key)
        logger.warning(
            f"Generated new encryption key and saved to '{key_path}'.\nSaving keys is not recommended for production use."
        )
        return key

    def list_collections(self) -> List[str]:
        """
        Get the names of all collections accessible via the client.

        Returns:
            A list of collection names.

        Raises:
            CyborgDBError: If the list of collections could not be retrieved.
        """
        try:
            response = self.api.collections.list_collections()
            return response.collections
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list collections")
            cause = safe_cause(e)
        raise error from cause

    def list_indexes(self) -> List[str]:
        """Deprecated: use :meth:`list_collections`."""
        warn_deprecated("list_indexes()", "list_collections()")
        return self.list_collections()

    def create_collection(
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
    ) -> Collection:
        """
        Create and return a new encrypted collection (a DiskIVF index).

        At least one of ``encryption_key`` or ``kms_name`` must be provided, and
        the service accepts exactly one of them:

        - ``encryption_key`` only — the SDK supplies the 32-byte wrapping key;
          the service records the collection as ``provider: none`` and does no
          KMS round-trips. The same key must be re-supplied to
          ``load_collection``.
        - ``kms_name`` only — the service generates the key and wraps it under
          the named ``kms.registry`` entry (``aws-kms`` / ``aws``); the SDK
          never sees the plaintext key, and ``load_collection`` needs no key.

        Supplying both is forwarded as-is and rejected by the service with a
        400, for every provider: the named slot already determines the key
        source, so an SDK-supplied key is contradictory. Note that ``none`` is
        not a registry slot type — the no-KMS path is reached by omitting
        ``kms_name``, not by naming a ``provider: none`` slot.

        ``storage_precision`` selects the on-disk rerank-vector format, chosen
        at create time and immutable. ``float32`` (the default) keeps full
        precision; ``float16`` halves storage at a small precision cost. The
        four TurboQuant tiers ``tq12`` / ``tq8`` / ``tq6`` / ``tq4`` pack
        12 / 8 / 6 / 4 bits per dimension, trading a little recall and latency
        for a large storage saving — ``tq4`` is the most aggressive (~8x
        smaller, ~94% recall@100). Every tier works with every metric.

        ``metadata_schema`` is the per-field metadata indexing policy, fixed at
        create time and immutable::

            {"title": {"filterable": True, "pattern": True},
             "blob":  {"filterable": False}}

        Fields left out are filterable (opt-out posture). ``filterable`` builds
        inverted-index postings; ``pattern`` additionally builds a regex
        dictionary and requires ``filterable=True``. On :meth:`Collection.query`
        this only decides how a filter is resolved — index vs. post-filter, same
        rows either way. On :meth:`Collection.query_metadata` it is enforced:
        only ``pattern`` fields accept ``$regex``/``$contains``, and
        non-filterable fields cannot be filtered on at all.

        A third policy, ``full_text``, routes the field's string value through
        the BM25 analyzer instead of exact-match indexing, making it searchable
        by :meth:`Collection.query_metadata` (``text=...``) and hybrid
        :meth:`Collection.query` (``text=...``). ``full_text=True`` implies
        ``filterable=False`` and is incompatible with ``pattern=True``::

            {"body": {"full_text": True}}

        ``text_fields`` is shorthand for marking fields ``full_text=True`` in
        ``metadata_schema``. ``bm25_k1`` (term-frequency saturation, default
        1.2) and ``bm25_b`` (length-normalization strength, default 0.75) tune
        the scorer; both require at least one full-text field. BM25 search is
        opt-in and derived — a collection with no full-text field writes no
        BM25 config at all.

        ``index_key`` is the deprecated name for ``encryption_key``; passing
        both is a ``ValidationError``.
        """
        encryption_key = renamed_argument(
            "encryption_key", encryption_key, "index_key", index_key
        )
        if encryption_key is None and kms_name is None:
            raise ValidationError(
                "create_collection requires encryption_key, kms_name, or both"
            )

        if encryption_key is not None:
            validate_encryption_key(encryption_key)

        validate_bm25_params(bm25_k1, bm25_b)

        try:
            # Build the handle first (no network I/O); it owns the single
            # hex encoding of the key, which we reuse for the request below.
            collection = Collection(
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

            self.api.collections.create_collection(
                create_collection_request=request,
                _headers=self._request_headers(),
            )

            return collection

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to create collection")
            cause = safe_cause(e)
        raise error from cause

    def create_index(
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
    ) -> Collection:
        """Deprecated: use :meth:`create_collection`, which takes the same
        arguments with ``collection_name`` and ``encryption_key`` in place of
        ``index_name`` and ``index_key``."""
        warn_deprecated("create_index()", "create_collection()")
        return self.create_collection(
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

    def load_collection(
        self,
        collection_name: str,
        encryption_key: Optional[bytes] = None,
        *,
        index_key: Optional[bytes] = None,
    ) -> Collection:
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
            collection = Collection(
                collection_name=collection_name,
                encryption_key=encryption_key,
                api=self.api,
                api_client=self.api_client,
            )

            # Probe the describe endpoint so a missing/inaccessible collection
            # raises here instead of silently returning a phantom handle.
            # The probe also primes the handle's metadata cache.
            collection._describe()

            return collection

        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(
                e, f"Failed to load collection '{collection_name}'"
            )
            cause = safe_cause(e)
        raise error from cause

    def load_index(
        self, index_name: str, index_key: Optional[bytes] = None
    ) -> Collection:
        """Deprecated: use :meth:`load_collection`, which takes
        ``collection_name`` and ``encryption_key`` in place of ``index_name``
        and ``index_key``."""
        warn_deprecated("load_index()", "load_collection()")
        return self.load_collection(index_name, index_key)

    def get_health(self) -> Dict[str, str]:
        """
        Get the health status of the CyborgDB instance.

        Returns:
            A dictionary containing health status information.

        Raises:
            CyborgDBError: If the health status could not be retrieved.
        """
        try:
            return self.api.service.health_check()
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get health status")
            cause = safe_cause(e)
        raise error from cause

    def get_training_status(self) -> Dict[str, Any]:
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
            response = self.api.collections.get_training_status()
            return parse_training_status(response)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to get training status")
            cause = safe_cause(e)
        raise error from cause

    def list_embedding_models(self) -> List[Dict[str, Any]]:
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
            response = self.api.service.list_embedding_models()
            return parse_embedding_models(response)
        except _TRANSLATED_ERRORS as e:
            error = translate_api_error(e, "Failed to list embedding models")
            cause = safe_cause(e)
        raise error from cause
