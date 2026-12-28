<p align="center">
  <a href="https://www.cyborg.co">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cyborginc/cyborgdb-py/main/assets/cyborgdb-logo-dark.svg">
      <img src="https://raw.githubusercontent.com/cyborginc/cyborgdb-py/main/assets/cyborgdb-logo-light.svg" alt="CyborgDB" width="320">
    </picture>
  </a>
</p>

# CyborgDB Python SDK

![PyPI - Version](https://img.shields.io/pypi/v/cyborgdb)
![PyPI - License](https://img.shields.io/pypi/l/cyborgdb)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/cyborgdb)

The **CyborgDB Python SDK** is the Python client for [CyborgDB](https://www.cyborg.co), an encrypted vector database from Cyborg Inc. CyborgDB performs vector search on encrypted data (encryption-in-use) and is self-hosted in your environment: Cyborg Inc. never receives your keys, vectors, or queries. The backing store holds only ciphertext, and only the final top-k candidates are decrypted, transiently, to rerank. Built for Python, it fits into existing AI and data workflows.

This SDK talks to `cyborgdb-service`, which you self-host alongside your app. The [Docker quickstart](https://docs.cyborg.co/versions/latest/service/guides/intro/quickstart-docker) starts the service and reaches a first query in a few minutes.

## Key Features

- **Encryption-in-use**: Search runs over ciphertext; only the final top-k candidates are decrypted, transiently, in the service to rerank
- **Encrypted ANN**: Disk-backed encrypted DiskIVF index ([benchmarks](https://www.cyborg.co/performance))
- **Filters on encrypted metadata**: Combine vector similarity with equality and range predicates in a single request
- **BYOK / HYOK**: Wrap per-collection keys with AWS KMS or AWS Secrets Manager, or hold the key client-side — you control the key material
- **Per-tenant key isolation**: Per-collection, per-user keys with cryptographic RBAC; revoke a user and their keys are erased
- **Pythonic API**: Familiar client/collection interface that integrates with existing Python AI workflows

## Getting Started

To get started in minutes, check out the [Docker quickstart](https://docs.cyborg.co/versions/latest/service/guides/intro/quickstart-docker).


### Install the SDK

1. Install [cyborgdb-service](https://hub.docker.com/r/cyborginc/cyborgdb-service) — the [Docker quickstart](https://docs.cyborg.co/versions/latest/service/guides/intro/quickstart-docker) walks through it:

```bash
# Pull the CyborgDB Service image
docker pull cyborginc/cyborgdb-service

# Or install via pip
pip install cyborgdb-service
```

2. Install `cyborgdb` SDK:

```bash
# Install the CyborgDB Python SDK
pip install cyborgdb
```

### Store and query vectors

```python
from cyborgdb import Client

client = Client(
    "http://localhost:8000", "your-service-root-key"
)  # api_key optional; only if the service was started with one

# Generate a 32-byte encryption key
encryption_key = client.generate_key()

# Create an encrypted collection
collection = client.create_collection(
    collection_name="my-collection", encryption_key=encryption_key
)

# Add encrypted vector items
items = [
    {
        "id": "doc1",
        "vector": [0.1] * 128,  # Replace with real embeddings
        "document": "Hello world!",
        "metadata": {"category": "greeting", "language": "en"},
    },
    {
        "id": "doc2",
        "vector": [0.1] * 128,  # Replace with real embeddings
        "document": "Bonjour le monde!",
        "metadata": {"category": "greeting", "language": "fr"},
    },
]

collection.upsert(items)

# Query the encrypted collection
query_vector = [0.2] * 128  # 128 dimensions
results = collection.query(query_vectors=query_vector, top_k=5, include=["distance"])

# Print the results
for result in results:
    print(f"ID: {result['id']}, Distance: {result['distance']}")
# ID: doc1, Distance: 1.1314
# ID: doc2, Distance: 1.1314
```

### Run batch queries
```python
# Search with multiple query vectors simultaneously
query_vectors = [[0.1] * 128, [0.2] * 128]

batch_results = collection.query(
    query_vectors=query_vectors, top_k=5, include=["distance"]
)

# Print the results (batch queries return list of lists)
for i, query_results in enumerate(batch_results):
    print(f"\nResults for query {i}:")
    for result in query_results:
        print(f"  ID: {result['id']}, Distance: {result['distance']}")
# Results for query 0:
#   ID: doc1, Distance: 0.0000
#   ID: doc2, Distance: 0.0000
#
# Results for query 1:
#   ID: doc1, Distance: 1.1314
#   ID: doc2, Distance: 1.1314
```

### Filter results by metadata
```python
# Search with metadata filters
query_vector = [0.1] * 128
results = collection.query(
    query_vectors=query_vector,
    top_k=10,
    n_probes=1,
    greedy=False,
    filters={"category": "greeting", "language": "en"},
    include=["distance", "metadata"],
)

# Print the results
for result in results:
    print(
        f"ID: {result['id']}, Distance: {result['distance']}, Metadata: {result['metadata']}"
    )
# ID: doc1, Distance: 0.0000, Metadata: {'category': 'greeting', 'language': 'en'}
```

### Bring Your Own Key (BYOK) via KMS

When the service is configured with a `kms.registry` entry, the SDK can
delegate key management entirely to the server-side KMS. The service
generates the data encryption key, wraps it under the named KMS slot, and
persists the envelope — the SDK never sees or holds the key.

```python
# Create a KMS-backed collection — no encryption_key from the SDK side.
# 'vendor-kms-slot' must match an entry in the service's cyborgdb.yaml.
collection = client.create_collection(
    collection_name="kms-backed-collection",
    kms_name="vendor-kms-slot",
    dimension=128,
    metric="euclidean",
)

# Reopening the collection later doesn't require a key either; the service
# resolves the data key from the collection's stored KMS envelope.
loaded = client.load_collection(collection_name="kms-backed-collection")
loaded.upsert(items)
```

Alternatively, the SDK can supply the key itself — pass `encryption_key` and
omit `kms_name`. This is the no-KMS path, which the service records internally
as `provider: none`:

```python
collection = client.create_collection(
    collection_name="sdk-keyed-collection",
    encryption_key=encryption_key,
    dimension=128,
)
```

Supply **exactly one** of `encryption_key` / `kms_name` — passing both is rejected
by the service with a 400, since the named slot already determines the key
source.

### Control access with per-user keys

When the service runs with a root admin key (`CYBORGDB_ROOT_API_KEY`) set, RBAC
is enabled. The root can mint **per-user API keys** scoped to a single collection,
each with a `read` / `write` permission set. Permissions are enforced
*cryptographically*: a user's wrapped data-encryption keys **are** their
permission set. A read-only user cannot decrypt for a write operation;
revoking a user erases their keys.

```python
# Admin (root) client: mint users on an existing collection.
admin = Client(base_url, api_key=SERVICE_ROOT_KEY)
collection = admin.load_collection(
    collection_name="kms-backed-collection"
)  # KMS-backed (see BYOK)

reader = collection.create_user(permissions=["read"])
writer = collection.create_user(permissions=["read", "write"])
# Each returns {'user_id': '<hex>', 'api_key': 'cdbk_...'} — the api_key is
# shown ONCE and never stored by the service. Hand it to the user securely.

collection.list_users()  # [{'user_id': ..., 'permissions': [...]}, ...]
collection.delete_user(reader["user_id"])  # revoke; the key stops working immediately
```

A user authenticates with their `cdbk_` key and needs no encryption key of their
own — they load the collection by name and the service opens it with the user's
own key:

```python
user = Client(base_url, api_key=reader["api_key"])
coll = user.load_collection(collection_name="kms-backed-collection")  # no key
coll.query(query_vectors=[...], top_k=5)  # allowed for 'read'
coll.upsert(items)  # raises ValueError for read-only users
```

> User keys work on KMS-backed collections and on collections created with an
> `encryption_key`. For the latter, the admin loads the collection with its key
> to manage users; the user still loads it with no key.

### Async usage

`AsyncClient` and `AsyncCollection` are native asyncio counterparts of
`Client` and `Collection`, backed by `httpx`. Every method that talks to the
service has the same name, parameters and return value as the sync version and
is awaited:

```python
import asyncio
import numpy as np
from cyborgdb import AsyncClient


async def main():
    # The client owns a connection pool; `async with` closes it on exit
    # (or call `await client.close()` yourself).
    async with AsyncClient(base_url, api_key=api_key) as client:
        collection = await client.load_collection(
            collection_name="my-collection", encryption_key=encryption_key
        )

        results = await collection.query(
            query_vectors=np.random.rand(128), top_k=5, include=["distance"]
        )
        for r in results:
            print(f"ID: {r['id']}, Distance: {r['distance']:.4f}")

        # Independent calls run concurrently on one connection pool.
        batches = await asyncio.gather(
            collection.query(query_vectors=np.random.rand(128), top_k=5),
            collection.query(query_vectors=np.random.rand(128), top_k=5),
        )


asyncio.run(main())
```

One difference: the describe-backed attributes that are properties on
`Collection` are **async methods** on `AsyncCollection`, because a property
cannot be awaited. `collection_name` needs no request and stays a property.

```python
collection.dimension  # sync: property
await collection.dimension()  # async: method; same for metric, n_lists,
# metadata_schema and bm25
collection.collection_name  # plain property on both
```

Collection handles share the client's connection pool, so close the client once
when you are done with all of its collections. See `examples/fastapi_example.py`
for opening a client and collection in a FastAPI lifespan.

### Names renamed in v0.19

v0.19 renames indexes to collections, the index key to the encryption key, and
an item's contents to its document. The old names still work and raise a
`DeprecationWarning` naming the replacement; they will be removed in a future
release. Passing an old name together with its new one is a `ValidationError`.

| Old name | New name |
| --- | --- |
| `create_index`, `load_index`, `list_indexes` | `create_collection`, `load_collection`, `list_collections` |
| `EncryptedIndex`, `AsyncEncryptedIndex` | `Collection`, `AsyncCollection` |
| `index_name`, `index_key` | `collection_name`, `encryption_key` |
| `delete_index()` | `delete_collection()` |
| item key `"contents"`, `include=["contents"]` | `"document"`, `include=["document"]` |
| `upsert_binary(contents=...)` | `upsert_binary(documents=...)` |
| `query(query_contents=...)` | `query(query_document=...)` |

Results keep the old keys alongside the new ones for now: `get()` items carry
`contents` next to `document`, `describe()` carries `index_name` next to
`collection_name`, and `get_training_status()` carries `training_indexes` and
`queued_indexes` next to `training_collections` and `queued_collections`.
`get_training_status()` no longer returns `retrain_threshold`, and nothing
replaces it: code that reads `status["retrain_threshold"]` now raises `KeyError`.

### Logging

Failed calls raise a typed exception (for example `NotFoundError`) carrying the
status code, request ID, and server detail; the SDK does not log them. To see a
one-line diagnostic when a request fails (an error response from the service, a
network error, or arguments rejected while building the request), enable debug
logging on the `cyborgdb` logger. Argument checks the SDK runs before building a
request raise without logging.

```python
import logging

logging.basicConfig()
logging.getLogger("cyborgdb").setLevel(logging.DEBUG)
```

## Documentation

For more information on CyborgDB, see the [Cyborg Docs](https://docs.cyborg.co).

## License

The CyborgDB Python SDK is licensed under the MIT License.
