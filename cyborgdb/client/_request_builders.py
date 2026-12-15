"""Transport-free request assembly and response parsing shared by the sync
and async clients.

Each builder takes a ``models`` namespace (``cyborgdb.openapi_client.models``
or ``cyborgdb.openapi_client_async.models``) and instantiates the request
classes from it, so the sync client never receives async models and vice
versa. Response parsers duck-type the deserialized response objects, which
expose the same attributes in both generated packages.

Nothing in this module performs I/O.
"""

import base64
import datetime as _dt
import json
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from cyborgdb._deprecation import warn_deprecated
from cyborgdb.exceptions import ValidationError, _ArgumentTypeError

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
_MS = _dt.timedelta(milliseconds=1)


def coerce_datetimes(value):
    """Recursively replace datetime/date objects with integer epoch milliseconds.

    No single stdlib function covers every case here: ``datetime.timestamp()``
    interprets naive datetimes using the local system timezone, but the engine
    contract requires naive → UTC. We also need recursive traversal so nested
    filter dicts (``$and``/``$or``/``$in``) are coerced transparently.

    Naive datetimes are treated as UTC. Sub-millisecond precision is truncated.
    Strings, numbers, and other types pass through unchanged.
    """
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.timezone.utc)
        return (value - _EPOCH) // _MS
    if isinstance(value, _dt.date):
        midnight = _dt.datetime.combine(value, _dt.time(), tzinfo=_dt.timezone.utc)
        return (midnight - _EPOCH) // _MS
    if isinstance(value, dict):
        return {k: coerce_datetimes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [coerce_datetimes(item) for item in value]
    return value


def validate_encryption_key(encryption_key: bytes) -> None:
    """Raise ValidationError unless ``encryption_key`` is a 32-byte ``bytes`` object."""
    if not isinstance(encryption_key, bytes) or len(encryption_key) != 32:
        raise ValidationError("encryption_key must be a 32-byte bytes object")


def apply_full_text_implication(
    metadata_schema: Optional[Dict[str, Dict[str, bool]]],
) -> Optional[Dict[str, Dict[str, bool]]]:
    """Make ``full_text=True`` imply ``filterable=False`` unless set explicitly.

    The generated ``MetadataFieldPolicy`` fills ``filterable=True`` by default,
    which the service reads as an explicit conflict with ``full_text``.
    Stopgap until the service schema drops that default (cyborgdb-core#2393).
    """
    if metadata_schema is not None and not isinstance(metadata_schema, dict):
        raise ValidationError(
            "metadata_schema must be a dict mapping field names to policy dicts"
        )
    if not metadata_schema:
        return metadata_schema
    return {
        field: {"filterable": False, **policy}
        if isinstance(policy, dict) and policy.get("full_text")
        else policy
        for field, policy in metadata_schema.items()
    }


def validate_bm25_params(
    bm25_k1: Optional[float],
    bm25_b: Optional[float],
) -> None:
    """Reject non-finite BM25 tuning values before the request is built.

    JSON cannot carry nan/inf: the async transport (httpx) refuses to
    serialize them with a bare ``ValueError``, while the sync transport would
    emit the non-standard ``NaN`` literal and leave the rejection to the
    service. Both must surface as this SDK's ``ValidationError``. Range checks
    stay with the service; only transportability is enforced here.
    """
    for name, value in (("bm25_k1", bm25_k1), ("bm25_b", bm25_b)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValidationError(f"{name} must be a finite number (got {value})")


def request_headers(api_key: Optional[str]) -> Dict[str, str]:
    """Headers for data-path calls. ``X-API-Key`` is only included when one is
    configured: with auth disabled the SDK may be constructed without a key and
    must not send an empty header."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def _float32_list(vector):
    """Normalize a vector to a float32 list so JSON serialization matches the
    binary path. Non-array inputs pass through unchanged."""
    if isinstance(vector, np.ndarray):
        return vector.astype(np.float32).tolist()
    if isinstance(vector, list):
        return np.array(vector, dtype=np.float32).tolist()
    return vector


def _vectors_to_b64(vectors: np.ndarray) -> str:
    """Little-endian float32 bytes, base64-encoded, for cross-platform transfer."""
    if vectors.dtype != np.dtype("<f4"):
        vectors = vectors.astype("<f4")
    return base64.b64encode(vectors.tobytes()).decode("ascii")


def _encode_document(value):
    """Send a bytes-like document as its UTF-8 text; strings pass through.

    The service transports documents as JSON strings, so bytes that aren't
    valid UTF-8, and strings with no UTF-8 form (lone surrogates, e.g. from
    ``surrogateescape``), can't round-trip and are rejected here.
    """
    if isinstance(value, (bytes, bytearray)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValidationError(
                f"document must be valid UTF-8 (invalid byte at position {e.start})"
            ) from None
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as e:
            raise ValidationError(
                f"document must be valid UTF-8 (lone surrogate at position {e.start})"
            ) from None
    return value


def _same_text(a, b) -> bool:
    """Whether two document values hold the same text: equal strings, or equal
    bytes once a string is encoded as UTF-8."""
    if a is b or a == b:
        return True
    if a is None or b is None:
        return False
    try:
        as_bytes = [
            v.encode("utf-8") if isinstance(v, str) else bytes(v) for v in (a, b)
        ]
    except (TypeError, ValueError, UnicodeEncodeError):
        return False
    return as_bytes[0] == as_bytes[1]


def _item_document(item_dict: Dict[str, Any]):
    """The item's text, from ``document`` or its deprecated key ``contents``.
    Returns ``(present, value)``. Both keys with the same text is accepted, so
    an item read back by ``get()`` (which carries both) can be upserted as is;
    both with different text is a ValidationError."""
    if "contents" in item_dict:
        if "document" in item_dict:
            if _same_text(item_dict["document"], item_dict["contents"]):
                return True, item_dict["document"]
            raise ValidationError(
                "an item has both 'document' and its deprecated name 'contents', "
                "with different text; use only 'document'"
            )
        warn_deprecated("the item key 'contents'", "'document'", stacklevel=5)
        return True, item_dict["contents"]
    if "document" in item_dict:
        return True, item_dict["document"]
    return False, None


def hybrid_query_kwargs(
    text: Optional[str],
    text_fields: Optional[List[str]],
    text_field_weights: Optional[List[float]],
    require_all_terms: Optional[bool],
    alpha: Optional[float],
    rrf_k: Optional[float],
    window_mult: Optional[int],
) -> Dict[str, Any]:
    """The hybrid text-leg knobs that were actually set. Only non-None values
    are forwarded so an index without full_text fields keeps seeing text-free
    requests."""
    return {
        k: v
        for k, v in {
            "text": text,
            "text_fields": text_fields,
            "text_field_weights": text_field_weights,
            "require_all_terms": require_all_terms,
            "alpha": alpha,
            "rrf_k": rrf_k,
            "window_mult": window_mult,
        }.items()
        if v is not None
    }


def build_upsert_request(
    models,
    collection_name: str,
    encryption_key_hex: Optional[str],
    arg1: Union[List[Dict[str, Any]], List[str]],
    arg2: Optional[Any],
):
    """Assemble the JSON ``UpsertRequest`` for ``upsert``.

    ``arg1`` is a list of item dicts (``arg2`` is None) or a list of ids with
    ``arg2`` a non-numpy sequence of vectors. The numpy ``arg2`` case is routed
    to the binary endpoint by the caller before reaching here.
    """
    items = []

    if arg2 is None:
        if not isinstance(arg1, list) or not all(
            isinstance(item, dict) for item in arg1
        ):
            raise _ArgumentTypeError(
                "When arg2 is None, arg1 must be a list of dictionaries"
            )

        for item_dict in arg1:
            if "id" not in item_dict:
                raise ValidationError("Each item dictionary must contain an 'id' field")

            item = {"id": item_dict["id"]}

            if "vector" in item_dict:
                item["vector"] = _float32_list(item_dict["vector"])

            has_document, document = _item_document(item_dict)
            if has_document:
                item["document"] = _encode_document(document)

            if "metadata" in item_dict:
                item["metadata"] = coerce_datetimes(item_dict["metadata"])

            items.append(item)
    else:
        if not isinstance(arg1, list):
            raise _ArgumentTypeError("arg1 must be a list of IDs")

        if len(arg1) != len(arg2):
            raise ValidationError("Number of IDs must match number of vectors")

        for id_val, vector in zip(arg1, arg2):
            items.append({"id": str(id_val), "vector": _float32_list(vector)})

    return models.UpsertRequest(
        items=items,
        encryption_key=encryption_key_hex,
        collection_name=collection_name,
    )


def _wrap_binary_documents(
    documents: Optional[List[Optional[Union[str, bytes, bytearray]]]],
):
    """Encode per-item documents as UTF-8 text, the same way ``upsert()``
    does on the JSON path.

    ``None`` becomes ``""`` rather than staying ``None``, so the list stays
    aligned with ``ids`` however the serializer treats null entries. The
    service treats an empty document as absent, so the stored result is the
    same.
    """
    if documents is None:
        return None
    return ["" if value is None else _encode_document(value) for value in documents]


def build_binary_upsert_request(
    models,
    collection_name: str,
    encryption_key_hex: Optional[str],
    ids: List[str],
    vectors: np.ndarray,
    metadata: Optional[List[Optional[Dict[str, Any]]]],
    documents: Optional[List[Optional[Union[str, bytes]]]],
):
    """Validate the inputs and assemble the ``BinaryUpsertRequest``."""
    if not isinstance(vectors, np.ndarray):
        raise _ArgumentTypeError("vectors must be a numpy array")

    if vectors.ndim != 2:
        raise ValidationError(
            "vectors must be a 2D array of shape (n_vectors, dimension)"
        )

    # A dimension-0 batch would serialize as empty bytes, which the service
    # rejects as a 500 rather than a validation error.
    if vectors.shape[0] and vectors.shape[1] == 0:
        raise ValidationError("vectors must have a non-zero dimension")

    if len(ids) != vectors.shape[0]:
        raise ValidationError(
            f"Number of ids ({len(ids)}) must match number of vectors ({vectors.shape[0]})"
        )
    for name, values in (("metadata", metadata), ("documents", documents)):
        if values is not None and len(values) != len(ids):
            raise ValidationError(
                f"Number of {name} entries ({len(values)}) must match number of ids ({len(ids)})"
            )

    batch = models.BinaryVectorBatch(
        ids=ids,
        vectors_b64=_vectors_to_b64(vectors),
        dimension=vectors.shape[1],
        metadata=(
            [coerce_datetimes(m) for m in metadata] if metadata is not None else None
        ),
        document=_wrap_binary_documents(documents),
    )

    return models.BinaryUpsertRequest(
        collection_name=collection_name,
        encryption_key=encryption_key_hex,
        batch=batch,
    )


_QUERY_INCLUDE = ("distance", "metadata")
_GET_INCLUDE = ("vector", "document", "metadata")
# Accepted by get() besides _GET_INCLUDE: the deprecated name for "document".
_GET_INCLUDE_DEPRECATED = ("contents",)
DEFAULT_GET_INCLUDE = _GET_INCLUDE


def _check_include(
    include, allowed, method: str, hint: str = "", deprecated=()
) -> None:
    """Reject an ``include`` the service would 422, with the service's wording,
    before the request is sent. The generated request models would otherwise
    reject it with a bare pydantic error that isn't a ``CyborgDBError``."""
    if isinstance(include, str):
        message = (
            "include must be a list of field names, not a single string "
            f"(got {include!r}; use [{include!r}])"
        )
        raise ValidationError(message, detail=message)
    for field in include:
        if field not in allowed and field not in deprecated:
            valid = ", ".join(repr(f) for f in allowed)
            message = (
                f"{field!r} is not a valid include field for {method}(). "
                f"Valid values: {valid}.{hint}"
            )
            # detail mirrors the service's 422 so callers see one error shape.
            raise ValidationError(message, detail=message)


def validate_query_include(include: Optional[List[str]]) -> None:
    if include is not None:
        _check_include(
            include,
            _QUERY_INCLUDE,
            "query",
            ' To retrieve documents, call collection.get(ids, include=["document"])'
            " after querying.",
        )


def validate_get_include(include: List[str]) -> List[str]:
    """Check ``include`` and return it as the request sends it: the deprecated
    ``"contents"`` (which warns) becomes ``"document"``, without duplicates."""
    _check_include(include, _GET_INCLUDE, "get", deprecated=_GET_INCLUDE_DEPRECATED)
    if "contents" in include:
        warn_deprecated('include value "contents"', '"document"', stacklevel=4)
    sent: List[str] = []
    for field in include:
        field = "document" if field == "contents" else field
        if field not in sent:
            sent.append(field)
    return sent


def _query_options(
    top_k: Optional[int],
    n_probes: Optional[int],
    filters: Optional[Dict[str, Any]],
    include: Optional[List[str]],
    greedy: Optional[bool],
    rerank_mult: Optional[int],
) -> Dict[str, Any]:
    """The optional query knobs that were set, so None is never serialized."""
    validate_query_include(include)
    kwargs: Dict[str, Any] = {}
    if top_k is not None:
        kwargs["top_k"] = top_k
    if n_probes is not None:
        kwargs["n_probes"] = n_probes
    if greedy is not None:
        kwargs["greedy"] = greedy
    if rerank_mult is not None:
        kwargs["rerank_mult"] = rerank_mult
    if filters is not None:
        kwargs["filters"] = coerce_datetimes(filters)
    if include is not None:
        kwargs["include"] = include
    return kwargs


def build_query_request(
    models,
    collection_name: str,
    encryption_key_hex: Optional[str],
    query_vectors: Optional[Union[List[List[float]], List[float]]],
    query_document: Optional[str],
    top_k: Optional[int],
    n_probes: Optional[int],
    filters: Optional[Dict[str, Any]],
    include: Optional[List[str]],
    greedy: Optional[bool],
    rerank_mult: Optional[int],
    hybrid_kwargs: Dict[str, Any],
):
    """Assemble the JSON ``QueryRequest`` for ``query``.

    ``query_vectors`` is a flat list (single query), a list of vectors (batch),
    or None (a query by ``query_document``). Numpy input is routed to the binary endpoint
    by the caller before reaching here.

    Returns the request and whether exactly one query was sent (a flat vector,
    a batch of one, or a document), which decides the result shape.
    """
    vector_list = None
    is_single_query = False

    if query_vectors is not None:
        if isinstance(query_vectors, list):
            if not query_vectors:
                raise ValidationError("Empty list provided for `query_vectors`.")
            if isinstance(query_vectors[0], (list, np.ndarray)):
                vector_list = [_float32_list(v) for v in query_vectors]
            else:
                is_single_query = True
                vector_list = _float32_list(query_vectors)
        else:
            raise ValidationError("Invalid type for `query_vectors`")

    # The generated model accepts neither (both fields are optional), so
    # reject it here rather than send a request the service can't answer.
    # Pure BM25 search is query_metadata(text=...).
    if vector_list is None and query_document is None:
        raise ValidationError("query requires query_vectors or query_document")

    # One request model covers single and batch queries: query_vectors is
    # an anyOf(List[float], List[List[float]]) wrapper.
    query_kwargs = {
        "encryption_key": encryption_key_hex,
        "collection_name": collection_name,
        "query_vectors": (
            models.QueryRequestQueryVectors(vector_list)
            if vector_list is not None
            else None
        ),
    }
    if query_document is not None:
        query_kwargs["query_document"] = query_document
    query_kwargs.update(
        _query_options(top_k, n_probes, filters, include, greedy, rerank_mult)
    )
    query_kwargs.update(hybrid_kwargs)
    query_request = models.QueryRequest(**query_kwargs)

    single_query = (
        is_single_query
        or query_document is not None
        or (vector_list is not None and len(vector_list) == 1)
    )
    return query_request, single_query


def _parse_query_item(
    item: Dict[str, Any], include_distance: bool, include_metadata: bool
) -> Dict[str, Any]:
    result_item = {"id": item["id"]}
    if include_distance and item.get("distance") is not None:
        result_item["distance"] = item["distance"]
    # Hybrid (text=...) results carry a fused score instead of a distance, and
    # it is returned regardless of include.
    if item.get("score") is not None:
        result_item["score"] = item["score"]
    if "metadata" in item and include_metadata:
        result_item["metadata"] = item["metadata"]
    return result_item


def parse_query_response(
    response_json: Dict[str, Any],
    include: Optional[List[str]],
    single_query: bool = False,
) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Turn the raw JSON body of the query endpoint into plain result dicts.

    ``include=None`` keeps everything the server returned; otherwise distance
    and metadata are only kept when they were asked for.

    ``single_query`` flattens a batch-shaped answer of one result list: one
    query in always means a flat list out, whether or not the service
    flattened a batch of one server-side (older ones did, newer ones don't).
    """
    include_distance = include is None or "distance" in include
    include_metadata = include is None or "metadata" in include

    if "results" not in response_json:
        return []
    results = response_json["results"]
    if results and isinstance(results[0], list):
        batch_results = [
            [
                _parse_query_item(item, include_distance, include_metadata)
                for item in query_result
            ]
            for query_result in results
        ]
        if single_query and len(batch_results) == 1:
            return batch_results[0]
        return batch_results
    return [
        _parse_query_item(item, include_distance, include_metadata) for item in results
    ]


def build_binary_query_request(
    models,
    collection_name: str,
    encryption_key_hex: Optional[str],
    query_vectors: np.ndarray,
    top_k: Optional[int],
    n_probes: Optional[int],
    filters: Optional[Dict[str, Any]],
    include: Optional[List[str]],
    greedy: Optional[bool],
    rerank_mult: Optional[int],
    hybrid_kwargs: Dict[str, Any],
) -> Tuple[Any, bool]:
    """Validate ``query_vectors`` and assemble the ``BinaryQueryRequest``.

    Returns the request and whether exactly one query was sent (1D input or a
    one-row batch), which decides the result shape.
    """
    if not isinstance(query_vectors, np.ndarray):
        raise _ArgumentTypeError("query_vectors must be a numpy array")

    if query_vectors.ndim == 1:
        query_vectors = query_vectors.reshape(1, -1)
    elif query_vectors.ndim != 2:
        raise ValidationError(
            "query_vectors must be a 1D array (single query) or 2D array (batch queries)"
        )
    is_single_query = query_vectors.shape[0] == 1

    batch = models.BinaryQueryBatch(
        vectors_b64=_vectors_to_b64(query_vectors),
        dimension=query_vectors.shape[1],
    )

    request_kwargs = {
        "collection_name": collection_name,
        "encryption_key": encryption_key_hex,
        "batch": batch,
    }
    request_kwargs.update(
        _query_options(top_k, n_probes, filters, include, greedy, rerank_mult)
    )
    request_kwargs.update(hybrid_kwargs)
    return models.BinaryQueryRequest(**request_kwargs), is_single_query


def parse_binary_query_response(
    response, is_single_query: bool
) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Unwrap the binary query response into plain result dicts.

    Exactly one query (1D input or a one-row batch) always yields a flat
    list, even though the service answers a batch of one.
    """
    results = response.results.actual_instance
    if results and isinstance(results[0], list):
        batch_results = [
            [item.to_dict() for item in result_list] for result_list in results
        ]
        if is_single_query:
            return batch_results[0]
        return batch_results
    return [item.to_dict() for item in results]


def build_query_metadata_request(
    models,
    collection_name: str,
    encryption_key_hex: Optional[str],
    filters: Optional[Dict[str, Any]],
    top_k: Optional[int],
    order_by: Optional[Union[str, Dict[str, int]]],
    ascending: bool,
    text: Optional[str],
    text_fields: Optional[List[str]],
    text_field_weights: Optional[List[float]],
    require_all_terms: Optional[bool],
):
    """Normalize ``order_by`` and assemble the ``QueryMetadataRequest``."""
    # Accept core's {field: 1|-1} form; the service takes a field name plus a
    # direction flag.
    if isinstance(order_by, dict):
        if len(order_by) != 1:
            raise ValidationError(
                f"order_by dict must specify exactly one field, got {len(order_by)}"
            )
        ((order_by, direction),) = order_by.items()
        ascending = int(direction) >= 0

    request_kwargs = {
        "encryption_key": encryption_key_hex,
        "collection_name": collection_name,
        "filters": coerce_datetimes(filters or {}),
        "top_k": top_k,
        # order_by is an anyOf(str, {field: 1|-1}); after the normalization
        # above it is always a field name, so wrap the string.
        "order_by": models.QueryMetadataRequestOrderBy(order_by)
        if order_by is not None
        else None,
        "ascending": ascending,
    }
    for key, value in {
        "text": text,
        "text_fields": text_fields,
        "text_field_weights": text_field_weights,
        "require_all_terms": require_all_terms,
    }.items():
        if value is not None:
            request_kwargs[key] = value

    return models.QueryMetadataRequest(**request_kwargs)


def parse_query_metadata_response(response, text: Optional[str]) -> List[Dict]:
    """Rows as ``{"id"}``, plus ``score`` on the text path, matching core's
    ``list[MetadataResult]``. A filter-only query has nothing to score, so the
    key is absent rather than None."""
    rows = response.results or []
    if text:
        return [{"id": item.id, "score": item.score} for item in rows]
    return [{"id": item.id} for item in rows]


def parse_get_response(response, include: List[str]) -> List[Dict[str, Any]]:
    """Convert the get-vectors response into plain item dicts, keeping only the
    requested fields. Metadata that arrives as a JSON string is decoded.

    The text is returned as ``document`` and, for code written before v0.19,
    under the deprecated key ``contents`` too."""
    items = []
    if hasattr(response, "results"):
        for item in response.results:
            item_dict = {"id": item.id}

            if "vector" in include and hasattr(item, "vector"):
                item_dict["vector"] = item.vector

            if "document" in include and hasattr(item, "document"):
                item_dict["document"] = item.document
                item_dict["contents"] = item.document

            if "metadata" in include and hasattr(item, "metadata"):
                if isinstance(item.metadata, str):
                    try:
                        item_dict["metadata"] = json.loads(item.metadata)
                    except json.JSONDecodeError:
                        item_dict["metadata"] = {}
                else:
                    item_dict["metadata"] = item.metadata

            items.append(item_dict)

    return items


def parse_metadata_schema(schema) -> Dict[str, Dict[str, bool]]:
    """Describe's per-field policies as plain dicts, the shape
    ``create_collection`` accepts. An older service omits the field; that is ``{}``."""
    return {
        field: {
            "filterable": policy.filterable,
            "pattern": policy.pattern,
            "full_text": policy.full_text,
        }
        for field, policy in (schema or {}).items()
    }


def parse_bm25(config) -> Optional[Dict[str, Any]]:
    """Describe's BM25 config as a plain dict, or ``None`` without a
    ``full_text`` field."""
    if config is None:
        return None
    return {
        "k1": config.k1,
        "b": config.b,
        "analyzer_version": config.analyzer_version,
    }


def parse_describe_response(response) -> Dict[str, Any]:
    """The describe endpoint's response as a plain dict, so generated models
    never leak out of the wrapper. ``embedding_model`` is present only when
    the collection has one. The name is returned as ``collection_name`` and,
    for code written before v0.19, under the deprecated key ``index_name``."""
    described = {
        "collection_name": response.collection_name,
        "index_name": response.collection_name,
        "index_type": response.index_type,
        "dimension": response.dimension,
        "metric": response.metric,
        "storage_precision": response.storage_precision,
        "n_lists": response.n_lists,
        "training_state": response.training_state,
        "metadata_schema": parse_metadata_schema(response.metadata_schema),
        "bm25": parse_bm25(response.bm25),
    }
    if response.embedding_model:
        described["embedding_model"] = response.embedding_model
    return described


def parse_training_status(response) -> Dict[str, Any]:
    """The training queue as a plain dict. ``training_indexes`` and
    ``queued_indexes`` repeat ``training_collections`` and
    ``queued_collections`` under their deprecated names, for code written
    before v0.19."""
    training = list(response.training_collections)
    queued = list(response.queued_collections)
    return {
        "training_collections": training,
        "queued_collections": queued,
        "currently_training": response.currently_training,
        "worker_running": response.worker_running,
        "training_indexes": list(training),
        "queued_indexes": list(queued),
    }


def parse_embedding_models(response) -> List[Dict[str, Any]]:
    """One plain dict per model, with every field the service reports (today
    ``name``, ``revision``, ``dimension``, ``max_seq_length`` and
    ``normalize``)."""
    return [model.to_dict() for model in response.models or []]
