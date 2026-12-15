"""The names v0.19 renamed keep working, warn, and can't be mixed with the new
ones (no service).

index → collection, index_key → encryption_key, contents → document. Each old
name raises one DeprecationWarning that points at the caller, and passing an
old name together with its replacement is a ValidationError.
"""

import asyncio
import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

import cyborgdb
from cyborgdb import AsyncClient, AsyncCollection, Client, Collection
from cyborgdb.exceptions import ValidationError

KEY = bytes(range(32))
KEY_HEX = KEY.hex()


def _api_client():
    api_client = MagicMock()
    api_client.configuration.api_key = {}
    return api_client


def _collection(api):
    return Collection("c", KEY, api, _api_client())


def _client():
    client = Client("http://localhost:8000")
    client.api = MagicMock()
    return client


def _deprecated(old):
    """Expect exactly one DeprecationWarning naming ``old``, raised at a line
    in this file."""

    class _Check:
        def __enter__(self):
            self._catcher = warnings.catch_warnings(record=True)
            self.caught = self._catcher.__enter__()
            warnings.simplefilter("always")
            return self

        def __exit__(self, *exc):
            self._catcher.__exit__(*exc)
            if exc[0] is not None:
                return False
            ours = [
                w for w in self.caught if issubclass(w.category, DeprecationWarning)
            ]
            assert len(ours) == 1, [str(w.message) for w in ours]
            assert str(ours[0].message).startswith(f"{old} is deprecated"), str(
                ours[0].message
            )
            assert ours[0].filename == __file__, ours[0].filename
            return False

    return _Check()


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        yield


# --- module attributes -------------------------------------------------------


@pytest.mark.parametrize(
    "module,old,new",
    [
        (cyborgdb, "EncryptedIndex", Collection),
        (cyborgdb, "AsyncEncryptedIndex", AsyncCollection),
        (cyborgdb.client.client, "EncryptedIndex", Collection),
        (cyborgdb.client.encrypted_index, "EncryptedIndex", Collection),
        (cyborgdb.client.async_client, "AsyncEncryptedIndex", AsyncCollection),
        (cyborgdb.client.async_encrypted_index, "AsyncEncryptedIndex", AsyncCollection),
    ],
)
def test_old_class_names_resolve_to_the_new_classes(module, old, new):
    with _deprecated(old):
        assert getattr(module, old) is new


def test_create_index_request_is_still_importable():
    from cyborgdb.openapi_client.models import CreateCollectionRequest

    with _deprecated("CreateIndexRequest"):
        from cyborgdb.client.client import CreateIndexRequest
    assert issubclass(CreateIndexRequest, CreateCollectionRequest)


@pytest.mark.parametrize(
    "module, models",
    [
        ("cyborgdb.client.client", "cyborgdb.openapi_client.models"),
        ("cyborgdb.client.async_client", "cyborgdb.openapi_client_async.models"),
    ],
)
def test_create_index_request_maps_the_old_field_names(module, models):
    import importlib

    with _deprecated("CreateIndexRequest"):
        CreateIndexRequest = importlib.import_module(module).CreateIndexRequest
    assert issubclass(
        CreateIndexRequest, importlib.import_module(models).CreateCollectionRequest
    )
    key = "ab" * 32
    with pytest.warns(DeprecationWarning) as caught:
        direct = CreateIndexRequest(index_name="c", index_key=key)
        decoded = CreateIndexRequest.from_dict({"index_name": "c", "index_key": key})
    assert {w.filename for w in caught} == {__file__}
    assert len(caught) == 4
    for request in (direct, decoded):
        assert (request.collection_name, request.encryption_key) == ("c", key)
    with pytest.raises(ValidationError):
        CreateIndexRequest(index_name="c", collection_name="c")


def test_old_names_are_not_star_exported():
    assert "EncryptedIndex" not in cyborgdb.__all__
    assert "AsyncEncryptedIndex" not in cyborgdb.__all__


# --- client methods ----------------------------------------------------------


def _sent_create(client):
    return client.api.collections.create_collection.call_args.kwargs[
        "create_collection_request"
    ]


def test_create_collection_does_not_warn(no_warnings):
    client = _client()
    collection = client.create_collection("c", KEY, dimension=4)
    assert isinstance(collection, Collection)
    sent = _sent_create(client)
    assert (sent.collection_name, sent.encryption_key) == ("c", KEY_HEX)


def test_create_index_warns_and_sends_the_new_names():
    client = _client()
    with _deprecated("create_index()"):
        collection = client.create_index("c", KEY, dimension=4)
    assert isinstance(collection, Collection)
    assert collection.collection_name == "c"
    sent = _sent_create(client)
    assert (sent.collection_name, sent.encryption_key, sent.dimension) == (
        "c",
        KEY_HEX,
        4,
    )


def test_create_index_takes_its_old_keyword_names():
    client = _client()
    with _deprecated("create_index()"):
        client.create_index(index_name="c", index_key=KEY, dimension=4)
    assert _sent_create(client).encryption_key == KEY_HEX


def test_create_collection_index_key_warns():
    client = _client()
    with _deprecated("index_key"):
        client.create_collection("c", index_key=KEY)
    assert _sent_create(client).encryption_key == KEY_HEX


def test_create_collection_rejects_both_key_names():
    client = _client()
    with pytest.raises(ValidationError, match="index_key.*encryption_key"):
        client.create_collection("c", encryption_key=KEY, index_key=KEY)
    # Still a ValueError, as every ValidationError is.
    with pytest.raises(ValueError):
        client.create_collection("c", KEY, index_key=KEY)
    client.api.collections.create_collection.assert_not_called()


def test_load_index_warns_and_loads_the_collection():
    client = _client()
    with _deprecated("load_index()"):
        collection = client.load_index("c", KEY)
    assert collection.collection_name == "c"
    sent = client.api.collections.describe_collection.call_args.kwargs[
        "collection_operation_request"
    ]
    assert (sent.collection_name, sent.encryption_key) == ("c", KEY_HEX)


def test_load_collection_rejects_both_key_names():
    client = _client()
    with pytest.raises(ValidationError):
        client.load_collection("c", KEY, index_key=KEY)
    client.api.collections.describe_collection.assert_not_called()


def test_list_indexes_warns_and_lists_collections():
    client = _client()
    client.api.collections.list_collections.return_value = SimpleNamespace(
        collections=["a", "b"]
    )
    with _deprecated("list_indexes()"):
        assert client.list_indexes() == ["a", "b"]


# --- collection methods ------------------------------------------------------
#
# Each runs against Collection and AsyncCollection: the async methods repeat the
# sync ones by hand, so both are checked, including where the warning points.

# The generated-API calls the collection tests make, awaited on AsyncCollection.
_ASYNC_CALLS = (
    ("collections", "delete_collection"),
    ("vectors", "upsert_vectors"),
    ("vectors", "upsert_vectors_binary"),
    ("vectors", "get_vectors"),
    ("vectors", "query_vectors_without_preload_content"),
)


@pytest.fixture(params=["sync", "async"])
def kind(request):
    return request.param


def _api(kind):
    api = MagicMock()
    if kind == "async":
        for group, name in _ASYNC_CALLS:
            setattr(getattr(api, group), name, AsyncMock())
    return api


def _collection(api, kind="sync"):
    cls = AsyncCollection if kind == "async" else Collection
    return cls("c", KEY, api, _api_client())


def _call(collection, name, *args, **kwargs):
    """Call a collection method; an async one is awaited from a coroutine
    defined here, as callers do, so its warning points at this file."""
    method = getattr(collection, name)
    if isinstance(collection, AsyncCollection):

        async def run():
            return await method(*args, **kwargs)

        return asyncio.run(run())
    return method(*args, **kwargs)


def test_index_name_property_warns(kind):
    collection = _collection(_api(kind), kind)
    with _deprecated("index_name"):
        assert collection.index_name == "c"


def test_delete_index_warns_and_deletes_the_collection(kind):
    api = _api(kind)
    with _deprecated("delete_index()"):
        _call(_collection(api, kind), "delete_index")
    api.collections.delete_collection.assert_called_once()


def _sent_items(api):
    return api.vectors.upsert_vectors.call_args.kwargs["upsert_request"].to_dict()[
        "items"
    ]


def test_upsert_document_does_not_warn(kind, no_warnings):
    api = _api(kind)
    _call(
        _collection(api, kind),
        "upsert",
        [{"id": "a", "vector": [0.1], "document": "hi"}],
    )
    assert _sent_items(api)[0]["document"] == "hi"


def test_upsert_contents_key_warns_and_sends_document(kind):
    api = _api(kind)
    with _deprecated("the item key 'contents'"):
        _call(
            _collection(api, kind),
            "upsert",
            [{"id": "a", "vector": [0.1], "contents": "hi"}],
        )
    item = _sent_items(api)[0]
    assert item["document"] == "hi"
    assert "contents" not in item


def test_upsert_item_with_conflicting_keys_is_rejected(kind):
    api = _api(kind)
    with pytest.raises(ValidationError, match="'document'.*'contents'"):
        _call(
            _collection(api, kind),
            "upsert",
            [{"id": "a", "vector": [0.1], "document": "x", "contents": "y"}],
        )
    assert api.method_calls == []


def test_upsert_takes_an_item_read_back_by_get(kind, no_warnings):
    api = _api(kind)
    _call(
        _collection(api, kind),
        "upsert",
        [
            {"id": "a", "vector": [0.1], "document": "x", "contents": "x"},
            {"id": "b", "vector": [0.1], "document": "é", "contents": "é".encode()},
        ],
    )
    items = _sent_items(api)
    assert [item["document"] for item in items] == ["x", "é"]
    assert all("contents" not in item for item in items)


def _sent_batch(api):
    request = api.vectors.upsert_vectors_binary.call_args.kwargs
    return request["binary_upsert_request"].batch.to_dict()


def test_upsert_binary_contents_warns_and_sends_document(kind):
    api = _api(kind)
    vectors = np.zeros((2, 2), dtype=np.float32)
    with _deprecated("contents"):
        _call(
            _collection(api, kind),
            "upsert_binary",
            ["a", "b"],
            vectors,
            contents=["x", None],
        )
    assert _sent_batch(api)["document"] == ["x", ""]


def test_upsert_binary_rejects_both_names(kind):
    api = _api(kind)
    vectors = np.zeros((1, 2), dtype=np.float32)
    with pytest.raises(ValidationError, match="contents.*documents"):
        _call(
            _collection(api, kind),
            "upsert_binary",
            ["a"],
            vectors,
            documents=["x"],
            contents=["x"],
        )
    assert api.method_calls == []


def _query_api(kind):
    api = _api(kind)
    body = b'{"results": [{"id": "a", "distance": 0.5}]}'
    # The sync client reads status/data, the async one status_code/aread().
    raw = MagicMock(status=200, status_code=200, data=body)
    raw.aread = AsyncMock(return_value=body)
    api.vectors.query_vectors_without_preload_content.return_value = raw
    return api


def _sent_query(api):
    call = api.vectors.query_vectors_without_preload_content.call_args
    return call.kwargs["query_request"]


def test_query_contents_warns_and_sends_query_document(kind):
    api = _query_api(kind)
    with _deprecated("query_contents"):
        _call(_collection(api, kind), "query", query_contents="hello", top_k=1)
    assert _sent_query(api).query_document == "hello"


def test_query_rejects_both_names(kind):
    api = _query_api(kind)
    with pytest.raises(ValidationError):
        _call(_collection(api, kind), "query", query_document="a", query_contents="a")
    assert api.method_calls == []


def _get_api(kind, document="text"):
    api = _api(kind)
    api.vectors.get_vectors.return_value = SimpleNamespace(
        results=[SimpleNamespace(id="a", vector=[0.1], document=document, metadata={})]
    )
    return api


def test_get_defaults_to_document_and_keeps_the_contents_key(kind, no_warnings):
    api = _get_api(kind)
    [item] = _call(_collection(api, kind), "get", ["a"])
    sent = api.vectors.get_vectors.call_args.kwargs["get_request"]
    assert sent.include == ["vector", "document", "metadata"]
    assert item["document"] == item["contents"] == "text"


def test_get_include_contents_warns_and_asks_for_document(kind):
    api = _get_api(kind)
    with _deprecated('include value "contents"'):
        [item] = _call(
            _collection(api, kind), "get", ["a"], include=["contents", "document"]
        )
    sent = api.vectors.get_vectors.call_args.kwargs["get_request"]
    assert sent.include == ["document"]
    assert item == {"id": "a", "document": "text", "contents": "text"}


def test_training_status_keeps_training_indexes():
    client = _client()
    client.api.collections.get_training_status.return_value = SimpleNamespace(
        training_collections=["a", "b"],
        queued_collections=["b"],
        currently_training="a",
        worker_running=True,
    )
    status = client.get_training_status()
    assert status["training_indexes"] == status["training_collections"] == ["a", "b"]
    assert status["queued_indexes"] == status["queued_collections"] == ["b"]


# --- async -------------------------------------------------------------------


def _async_client():
    client = AsyncClient("http://localhost:8000")
    client.api = MagicMock()
    client.api.collections.create_collection = AsyncMock()
    client.api.collections.describe_collection = AsyncMock(
        return_value=SimpleNamespace(dimension=4, metric="cosine")
    )
    return client


def test_async_create_and_load_index_warn():
    async def run():
        client = _async_client()
        with _deprecated("create_index()"):
            created = await client.create_index("c", KEY, dimension=4)
        with _deprecated("load_index()"):
            loaded = await client.load_index("c", KEY)
        return client, created, loaded

    client, created, loaded = asyncio.run(run())
    assert isinstance(created, AsyncCollection)
    assert isinstance(loaded, AsyncCollection)
    sent = client.api.collections.create_collection.call_args.kwargs[
        "create_collection_request"
    ]
    assert (sent.collection_name, sent.encryption_key) == ("c", KEY_HEX)


def test_async_create_collection_rejects_both_key_names():
    client = _async_client()
    with pytest.raises(ValidationError):
        asyncio.run(client.create_collection("c", KEY, index_key=KEY))
    client.api.collections.create_collection.assert_not_called()


# --- LangChain store ---------------------------------------------------------


def _store(monkeypatch, **kwargs):
    langchain = pytest.importorskip("cyborgdb.integrations.langchain")
    if langchain.CyborgVectorStore is None:
        pytest.skip("LangChain dependencies are not installed")
    client = MagicMock()
    client.list_collections.return_value = []
    monkeypatch.setattr(langchain, "Client", MagicMock(return_value=client))
    store = langchain.CyborgVectorStore(
        api_key=None,
        base_url="http://localhost:8000",
        embedding="all-MiniLM-L6-v2",
        dimension=4,
        **kwargs,
    )
    return store, client


def test_store_new_names_do_not_warn(monkeypatch, no_warnings):
    store, client = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    assert store.collection_name == "c"
    created = client.create_collection.call_args.kwargs
    assert (created["collection_name"], created["encryption_key"]) == ("c", KEY)


def test_store_old_keywords_warn(monkeypatch):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        store, client = _store(monkeypatch, index_name="c", index_key=KEY)
    messages = [str(w.message) for w in caught]
    assert any(m.startswith("index_name is deprecated") for m in messages)
    assert any(m.startswith("index_key is deprecated") for m in messages)
    created = client.create_collection.call_args.kwargs
    assert (created["collection_name"], created["encryption_key"]) == ("c", KEY)
    with _deprecated("index"):
        assert store.index is store.collection


def test_from_texts_old_keywords_warn(monkeypatch):
    store, client = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    cls = type(store)
    client.reset_mock()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        built = cls.from_texts(
            [],
            "all-MiniLM-L6-v2",
            index_name="c2",
            index_key=KEY,
            api_key="k",
            dimension=4,
        )
    ours = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert sorted(str(w.message).split(" ")[0] for w in ours) == [
        "index_key",
        "index_name",
    ]
    assert {w.filename for w in ours} == {__file__}
    assert built.collection_name == "c2"
    created = client.create_collection.call_args.kwargs
    assert (created["collection_name"], created["encryption_key"]) == ("c2", KEY)


@pytest.mark.parametrize(
    "old, new, value",
    [
        ("index_name", "collection_name", "c2"),
        ("index_key", "encryption_key", b"k" * 32),
    ],
)
def test_store_old_attributes_are_still_assignable(monkeypatch, old, new, value):
    store, _ = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    with _deprecated(old):
        setattr(store, old, value)
    assert getattr(store, new) == value


def test_store_index_is_still_assignable(monkeypatch):
    store, _ = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    replacement = MagicMock()
    with _deprecated("index"):
        store.index = replacement
    assert store.collection is replacement


def test_store_rejects_both_names(monkeypatch):
    with pytest.raises(ValidationError):
        _store(monkeypatch, collection_name="c", index_name="c", encryption_key=KEY)


def test_store_delete_index_warns(monkeypatch):
    store, _ = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    with _deprecated("delete_index"):
        assert store.delete(delete_index=True) is True
    store.collection.delete_collection.assert_called_once()


@pytest.mark.parametrize(
    "new, old", [(False, True), (True, False), (True, True), (False, False)]
)
def test_store_delete_rejects_both_names(monkeypatch, new, old):
    store, _ = _store(monkeypatch, collection_name="c", encryption_key=KEY)
    with pytest.raises(ValidationError):
        store.delete(delete_collection=new, delete_index=old)
    with pytest.raises(ValidationError):
        asyncio.run(store.adelete(delete_collection=new, delete_index=old))
    store.collection.delete_collection.assert_not_called()
