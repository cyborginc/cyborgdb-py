"""
API Contract Test for CyborgDB Python SDK

This test rigorously verifies the complete public API surface of the CyborgDB Python SDK.
It validates:
- Exact function signatures (parameter names, order, defaults)
- Exact response formats (no missing or extra keys)
- Type constraints on all inputs and outputs
- That no unexpected parameters are accepted
"""

import os
import uuid
import inspect
import numpy as np
from typing import List, Dict, Any
import unittest
import urllib3
from dotenv import load_dotenv

import cyborgdb
from helpers import wait_for, wait_for_ids, wait_until_gone
from cyborgdb.openapi_client.models import (
    CreateCollectionRequest,
    DeleteRequest,
    GetRequest,
    CollectionOperationRequest,
    ListIDsRequest,
    QueryRequest,
    QueryRequestQueryVectors,
    TrainRequest,
    UpsertRequest,
)

# Load environment variables from .env.local
load_dotenv(".env.local")


def generate_test_vectors(
    num_vectors: int = 10, dimension: int = 128
) -> List[np.ndarray]:
    """Generate test vectors for API testing."""
    np.random.seed(42)  # Fixed seed for reproducibility
    return [np.random.rand(dimension).astype(np.float32) for _ in range(num_vectors)]


def generate_test_metadata(num_items: int = 10) -> List[Dict[str, Any]]:
    """Generate test metadata for API testing."""
    return [
        {"index": i, "category": f"cat_{i % 3}", "value": i * 10}
        for i in range(num_items)
    ]


def validate_exact_keys(data: dict, expected_keys: set, name: str):
    """Validate that a dict has exactly the expected keys - no more, no less."""
    actual_keys = set(data.keys())
    missing = expected_keys - actual_keys
    extra = actual_keys - expected_keys

    if missing:
        raise AssertionError(f"{name}: Missing required keys: {missing}")
    if extra:
        raise AssertionError(f"{name}: Unexpected extra keys: {extra}")


def validate_function_signature(func, expected_params: dict, func_name: str):
    """
    Validate function signature exactly matches expectations.

    expected_params format:
    {
        'param_name': {
            'position': 0,  # Expected position (excluding self)
            'default': inspect.Parameter.empty or actual default value,
            'annotation': type or None
        }
    }
    """
    sig = inspect.signature(func)
    params = dict(sig.parameters)

    # Remove 'self' if present
    if "self" in params:
        del params["self"]

    # Check exact parameter count
    if len(params) != len(expected_params):
        raise AssertionError(
            f"{func_name}: Parameter count mismatch. "
            f"Expected {len(expected_params)}, got {len(params)}. "
            f"Expected: {list(expected_params.keys())}, Got: {list(params.keys())}"
        )

    # Check each parameter
    param_list = list(params.items())
    for expected_name, expected_info in expected_params.items():
        position = expected_info["position"]

        # Check parameter exists at correct position
        if position >= len(param_list):
            raise AssertionError(
                f"{func_name}: Missing parameter '{expected_name}' at position {position}"
            )

        actual_name, actual_param = param_list[position]

        # Check name matches
        if actual_name != expected_name:
            raise AssertionError(
                f"{func_name}: Parameter name mismatch at position {position}. "
                f"Expected '{expected_name}', got '{actual_name}'"
            )

        # Check default value
        expected_default = expected_info.get("default", inspect.Parameter.empty)
        if actual_param.default != expected_default:
            raise AssertionError(
                f"{func_name}.{expected_name}: Default value mismatch. "
                f"Expected {expected_default!r}, got {actual_param.default!r}"
            )


class TestAPIContract(unittest.TestCase):
    """Test the complete API contract with rigid validation."""

    @classmethod
    def setUpClass(cls):
        """Set up test resources."""
        cls.base_url = os.getenv("CYBORGDB_BASE_URL", "http://localhost:8000")
        cls.api_key = os.getenv("CYBORGDB_API_KEY", "")
        cls.dimension = 384  # Use dimension matching embedding model
        cls.test_vectors = generate_test_vectors(10, cls.dimension)
        cls.test_metadata = generate_test_metadata(10)
        cls.collection_name = f"test_contract_{uuid.uuid4().hex[:8]}"
        cls.index_key = None
        cls.client = None
        cls.index = None

    @classmethod
    def tearDownClass(cls):
        """Clean up test resources."""
        if cls.index:
            try:
                cls.index.delete_collection()
            except Exception:
                pass

    def test_01_module_exports(self):
        """Test module exports exactly match expected set."""
        # Get all public exports
        actual_exports = {name for name in dir(cyborgdb) if not name.startswith("_")}

        # Define expected exports (core + optional)
        required_exports = {
            "Client",
            "Collection",
        }

        # These may have additional internal exports, but we check minimums
        missing = required_exports - actual_exports
        self.assertEqual(len(missing), 0, f"Missing required exports: {missing}")

        # Check if optional exports exist
        if "CyborgVectorStore" in actual_exports:
            print("Optional export CyborgVectorStore: available")

    def test_02_client_class_signatures(self):
        """Test Client class method signatures exactly."""
        # Test __init__ signature
        validate_function_signature(
            cyborgdb.Client.__init__,
            {
                "base_url": {"position": 0, "default": inspect.Parameter.empty},
                "api_key": {"position": 1, "default": None},
                "verify_ssl": {"position": 2, "default": None},
            },
            "Client.__init__",
        )

        # Test generate_key signature (static method)
        validate_function_signature(
            cyborgdb.Client.generate_key,
            {
                "save": {"position": 0, "default": False},
            },
            "Client.generate_key",
        )

        # Test other methods will be validated when we have a client instance

    def test_03_client_generate_key(self):
        """Test Client.generate_key() with exact response validation."""
        # Test with no arguments (should work)
        key = cyborgdb.Client.generate_key()
        self.assertIsInstance(key, bytes, "generate_key must return bytes")
        self.assertEqual(len(key), 32, "Key must be exactly 32 bytes")

        # Test that it accepts save argument
        key = cyborgdb.Client.generate_key(save=True)
        key2 = cyborgdb.Client.generate_key(save=True)
        self.assertEqual(key, key2, "Keys generated with save=True should be the same")

        # Test that it rejects unexpected arguments
        with self.assertRaises(TypeError):
            cyborgdb.Client.generate_key(unexpected_arg=123)

        # Test that explicit save=False generates a new key
        new_key = cyborgdb.Client.generate_key(save=False)
        self.assertNotEqual(
            new_key, key, "Keys generated with save=False should be different"
        )

        # Test that member function is able to recall the same key
        client = cyborgdb.Client(base_url=self.base_url, api_key=self.api_key)
        member_key = client.generate_key(save=True)
        self.assertEqual(
            member_key, key, "Keys generated with save=True should be the same"
        )

        # Test that is also works as a member function
        client = cyborgdb.Client(base_url=self.base_url, api_key=self.api_key)
        key = client.generate_key()
        self.assertIsInstance(key, bytes, "generate_key must return bytes")
        self.assertEqual(len(key), 32, "Key must be exactly 32 bytes")

        # Store for later use
        self.__class__.index_key = key

    def test_04_client_init(self):
        """Test Client initialization with strict parameter validation."""
        # Test with positional arguments
        client1 = cyborgdb.Client(self.base_url, self.api_key)
        self.assertIsInstance(client1, cyborgdb.Client)

        # Test with keyword arguments
        client2 = cyborgdb.Client(base_url=self.base_url, api_key=self.api_key)
        self.assertIsInstance(client2, cyborgdb.Client)

        # Test with optional verify_ssl
        client3 = cyborgdb.Client(self.base_url, self.api_key, True)
        self.assertIsInstance(client3, cyborgdb.Client)

        # Test with keyword + optional verify_ssl
        client4 = cyborgdb.Client(
            base_url=self.base_url, api_key=self.api_key, verify_ssl=True
        )
        self.assertIsInstance(client4, cyborgdb.Client)

        # Test that unexpected arguments are rejected
        with self.assertRaises(TypeError):
            cyborgdb.Client(
                base_url=self.base_url,
                api_key=self.api_key,
                unexpected_param="should fail",
            )

        # Store client for later use
        self.__class__.client = client1

        # Validate instance method signatures
        validate_function_signature(
            self.client.get_health,
            {},  # No parameters
            "Client.get_health",
        )

        validate_function_signature(
            self.client.list_collections,
            {},  # No parameters
            "Client.list_collections",
        )

        validate_function_signature(
            self.client.create_collection,
            {
                "collection_name": {
                    "position": 0,
                    "default": inspect.Parameter.empty,
                },
                "encryption_key": {"position": 1, "default": None},
                "kms_name": {"position": 2, "default": None},
                "dimension": {"position": 3, "default": None},
                "embedding_model": {"position": 4, "default": None},
                "metric": {"position": 5, "default": None},
                "storage_precision": {"position": 6, "default": None},
                "metadata_schema": {"position": 7, "default": None},
                "text_fields": {"position": 8, "default": None},
                "bm25_k1": {"position": 9, "default": None},
                "bm25_b": {"position": 10, "default": None},
                # Deprecated, keyword-only.
                "index_key": {"position": 11, "default": None},
            },
            "Client.create_collection",
        )

        validate_function_signature(
            self.client.load_collection,
            {
                "collection_name": {
                    "position": 0,
                    "default": inspect.Parameter.empty,
                },
                "encryption_key": {"position": 1, "default": None},
                # Deprecated, keyword-only.
                "index_key": {"position": 2, "default": None},
            },
            "Client.load_collection",
        )

        # The deprecated client methods keep their old signatures.
        validate_function_signature(
            self.client.list_indexes,
            {},  # No parameters
            "Client.list_indexes",
        )

        validate_function_signature(
            self.client.create_index,
            {
                "index_name": {"position": 0, "default": inspect.Parameter.empty},
                "index_key": {"position": 1, "default": None},
                "kms_name": {"position": 2, "default": None},
                "dimension": {"position": 3, "default": None},
                "embedding_model": {"position": 4, "default": None},
                "metric": {"position": 5, "default": None},
                "storage_precision": {"position": 6, "default": None},
                "metadata_schema": {"position": 7, "default": None},
                "text_fields": {"position": 8, "default": None},
                "bm25_k1": {"position": 9, "default": None},
                "bm25_b": {"position": 10, "default": None},
            },
            "Client.create_index",
        )

        validate_function_signature(
            self.client.load_index,
            {
                "index_name": {"position": 0, "default": inspect.Parameter.empty},
                "index_key": {"position": 1, "default": None},
            },
            "Client.load_index",
        )

    def test_05_client_get_health(self):
        """Test Client.get_health() with exact response format."""
        # Call with no arguments
        health = self.client.get_health()

        # Validate exact response structure
        self.assertIsInstance(health, dict)
        self.assertIn("status", health, "Health must contain 'status' key")

        # Test that it accepts no arguments
        with self.assertRaises(TypeError):
            self.client.get_health("unexpected_arg")

    def test_06_client_list_indexes(self):
        """Test Client.list_collections() with exact response format."""
        # Call with no arguments
        indexes = self.client.list_collections()

        # Validate exact response type
        self.assertIsInstance(indexes, list)
        for index_name in indexes:
            self.assertIsInstance(index_name, str, "Each index name must be a string")

        # Test that it accepts no arguments
        with self.assertRaises(TypeError):
            self.client.list_collections("unexpected_arg")

    def test_08_client_create_index(self):
        """Test Client.create_collection() with strict parameter validation."""
        # Test with all parameters
        index = self.client.create_collection(
            collection_name=self.collection_name,
            encryption_key=self.index_key,
            dimension=self.dimension,
            embedding_model=None,
            metric="cosine",
        )
        self.assertIsInstance(index, cyborgdb.Collection)

        self.assertEqual(index.collection_name, self.collection_name)
        self.assertEqual(index.dimension, self.dimension)
        self.assertEqual(index.metric, "cosine")

        # Clean up this index
        index.delete_collection()

        # Test with no dimension (auto-detected from first upsert)
        index = self.client.create_collection(
            collection_name=self.collection_name,
            encryption_key=self.index_key,
        )

        self.assertEqual(index.collection_name, self.collection_name)
        self.assertEqual(index.dimension, 0)
        self.assertEqual(index.metric, "euclidean")

        # Clean up this index
        index.delete_collection()

        # Test with storage_precision
        index = self.client.create_collection(
            collection_name=self.collection_name,
            encryption_key=self.index_key,
            dimension=self.dimension,
            storage_precision="float16",
        )

        self.assertEqual(index.dimension, self.dimension)

        # Clean up this index
        index.delete_collection()

        # Test with all defaults + embedding model
        index = self.client.create_collection(
            collection_name=self.collection_name,
            encryption_key=self.index_key,
            embedding_model="all-MiniLM-L6-v2",
        )
        self.assertIsInstance(index, cyborgdb.Collection)

        self.assertEqual(index.collection_name, self.collection_name)
        self.assertEqual(index.dimension, 384)  # all-MiniLM-L6-v2 dimension
        self.assertEqual(index.metric, "euclidean")

        # Store this one for later tests
        self.__class__.collection_name = self.collection_name

        # Store for later tests
        self.__class__.index = index

        # Validate Collection method signatures
        validate_function_signature(
            self.index.is_trained,
            {},  # No parameters
            "Collection.is_trained",
        )

        validate_function_signature(
            self.index.is_training,
            {},  # No parameters
            "Collection.is_training",
        )

        validate_function_signature(
            self.index.delete_collection,
            {},  # No parameters
            "Collection.delete_collection",
        )

        # Deprecated name, still callable the same way.
        validate_function_signature(
            self.index.delete_index,
            {},  # No parameters
            "Collection.delete_index",
        )

        validate_function_signature(
            self.index.list_ids,
            {},  # No parameters
            "Collection.list_ids",
        )

        validate_function_signature(
            self.index.describe,
            {},  # No parameters
            "Collection.describe",
        )

        validate_function_signature(
            self.index.get_num_vectors,
            {},  # No parameters
            "Collection.get_num_vectors",
        )

        validate_function_signature(
            self.index.query_metadata,
            {
                "filters": {"position": 0, "default": None},
                "top_k": {"position": 1, "default": None},
                "order_by": {"position": 2, "default": None},
                "ascending": {"position": 3, "default": True},
                "text": {"position": 4, "default": None},
                "text_fields": {"position": 5, "default": None},
                "text_field_weights": {"position": 6, "default": None},
                "require_all_terms": {"position": 7, "default": None},
            },
            "Collection.query_metadata",
        )

        # Check upsert signature - it has 2 parameters with second optional
        sig = inspect.signature(self.index.upsert)
        params = dict(sig.parameters)
        if "self" in params:
            del params["self"]
        self.assertEqual(len(params), 2, "upsert should have exactly 2 parameters")

        validate_function_signature(
            self.index.delete,
            {
                "ids": {"position": 0, "default": inspect.Parameter.empty},
            },
            "Collection.delete",
        )

        validate_function_signature(
            self.index.get,
            {
                "ids": {"position": 0, "default": inspect.Parameter.empty},
                "include": {
                    "position": 1,
                    "default": ("vector", "document", "metadata"),
                },
            },
            "Collection.get",
        )

        # Query is all-optional: the vector/content params plus the hybrid
        # (BM25 + vector) knobs that a full_text index unlocks.
        validate_function_signature(
            self.index.query,
            {
                "query_vectors": {"position": 0, "default": None},
                "query_document": {"position": 1, "default": None},
                "top_k": {"position": 2, "default": None},
                "n_probes": {"position": 3, "default": None},
                "filters": {"position": 4, "default": None},
                "include": {"position": 5, "default": None},
                "greedy": {"position": 6, "default": None},
                "rerank_mult": {"position": 7, "default": None},
                "text": {"position": 8, "default": None},
                "text_fields": {"position": 9, "default": None},
                "text_field_weights": {"position": 10, "default": None},
                "require_all_terms": {"position": 11, "default": None},
                "alpha": {"position": 12, "default": None},
                "rrf_k": {"position": 13, "default": None},
                "window_mult": {"position": 14, "default": None},
                # Deprecated, keyword-only.
                "query_contents": {"position": 15, "default": None},
            },
            "Collection.query",
        )

        validate_function_signature(
            self.index.train,
            {
                "n_lists": {"position": 0, "default": None},
                "batch_size": {"position": 1, "default": None},
                "max_iters": {"position": 2, "default": None},
                "tolerance": {"position": 3, "default": None},
                "max_memory": {"position": 4, "default": None},
            },
            "Collection.train",
        )

    def test_09_encrypted_index_properties(self):
        """Test Collection properties return exact expected types."""
        # Test index_name property
        name = self.index.collection_name
        self.assertIsInstance(name, str)
        self.assertEqual(name, self.collection_name)

        # Test the flat config properties (dimension/metric/n_lists)
        self.assertIsInstance(self.index.dimension, int)
        self.assertIsInstance(self.index.metric, str)
        self.assertIsInstance(self.index.n_lists, int)

    def test_09a_encrypted_index_describe(self):
        """Test Collection.describe() exact response format."""
        described = self.index.describe()

        # embedding_model is present because test_08 kept the embedding-model
        # index; it is left out for an index without one.
        validate_exact_keys(
            described,
            {
                "collection_name",
                "index_name",  # deprecated copy of collection_name
                "index_type",
                "dimension",
                "metric",
                "storage_precision",
                "n_lists",
                "training_state",
                "metadata_schema",
                "bm25",
                "embedding_model",
            },
            "Collection.describe",
        )
        self.assertEqual(described["collection_name"], self.collection_name)
        self.assertEqual(described["index_name"], self.collection_name)
        self.assertIsInstance(described["index_type"], str)
        self.assertEqual(described["dimension"], 384)
        self.assertEqual(described["metric"], "euclidean")
        self.assertEqual(described["storage_precision"], "float32")
        self.assertIsInstance(described["n_lists"], int)
        self.assertIn(described["training_state"], ["untrained", "training", "trained"])
        self.assertIsInstance(described["metadata_schema"], dict)
        self.assertIsNone(described["bm25"])
        self.assertIsInstance(described["embedding_model"], str)

        # Should accept no arguments
        with self.assertRaises(TypeError):
            self.index.describe("unexpected")

    def test_10_encrypted_index_is_trained(self):
        """Test Collection.is_trained() exact behavior."""
        # Should return exactly a bool
        trained = self.index.is_trained()
        self.assertIsInstance(trained, bool)
        self.assertIn(trained, [True, False])

        # Should accept no arguments
        with self.assertRaises(TypeError):
            self.index.is_trained("unexpected")

    def test_11_encrypted_index_is_training(self):
        """Test Collection.is_training() exact behavior."""
        # Should return exactly a bool
        training = self.index.is_training()
        self.assertIsInstance(training, bool)
        self.assertIn(training, [True, False])

        # Should accept no arguments
        with self.assertRaises(TypeError):
            self.index.is_training("unexpected")

    def test_12_encrypted_index_upsert(self):
        """Test Collection.upsert() parameter validation."""
        # Test 1: Prepare test data with contents as bytes (should work)
        items_bytes = []
        for i in range(2):
            item = {
                "id": str(i),
                "vector": self.test_vectors[i],
                "metadata": self.test_metadata[i],
                "document": f"test content {i}".encode("utf-8"),
            }
            items_bytes.append(item)

        # Test upsert with bytes contents (should work)
        result = self.index.upsert(items_bytes)
        self.assertIsNone(result, "upsert must return None")

        wait_for_ids(self.index, [it["id"] for it in items_bytes])

        # Test 2: Prepare test data with contents as strings with no vectors (auto-embed)
        items_strings = []
        for i in range(2, 5):
            item = {
                "id": str(i),
                "metadata": self.test_metadata[i],
                "document": f"test content {i}",
            }
            items_strings.append(item)

        # Test upsert with string contents (should work according to Contents model)
        result = self.index.upsert(items_strings)
        self.assertIsNone(result, "upsert must return None")

        # Test 4: Additional items using dict format
        items_remaining = []
        for i in range(5, 10):
            item = {
                "id": str(i),
                "vector": self.test_vectors[i % len(self.test_vectors)],
                "metadata": self.test_metadata[i % len(self.test_metadata)],
                "document": f"test content {i}".encode("utf-8"),
            }
            items_remaining.append(item)

        result = self.index.upsert(items_remaining)
        self.assertIsNone(result, "upsert must return None")

        # Test 3: Separate arrays format (documented as: upsert(ids, vectors))
        ids_array = [str(i) for i in range(10, 15)]
        vectors_array = self.test_vectors[5:10]

        # Test the documented separate arrays format
        result = self.index.upsert(ids_array, vectors_array)
        self.assertIsNone(result, "upsert must return None")

        # test_13 asserts every id 0-14 is visible, so wait for the whole
        # set rather than guessing at a propagation delay.
        wait_for_ids(self.index, [str(i) for i in range(15)])

    def test_13_encrypted_index_list_ids(self):
        """Test Collection.list_ids() exact response format."""
        ids = self.index.list_ids()

        # Must return a list of strings
        self.assertIsInstance(ids, list)
        for id_val in ids:
            self.assertIsInstance(id_val, str, "Each ID must be a string")

        # IDs should match what we upserted
        expected_ids = {str(i) for i in range(15)}
        self.assertEqual(set(ids), expected_ids, "list_ids returned unexpected IDs")

        # Should accept no arguments
        with self.assertRaises(TypeError):
            self.index.list_ids("unexpected")

    def test_13a_encrypted_index_get_num_vectors(self):
        """Test Collection.get_num_vectors() exact response format."""
        count = self.index.get_num_vectors()

        # Must be exactly an int (not a bool), counting the 15 ids test_12 upserted
        self.assertIs(type(count), int)
        self.assertEqual(count, 15)

        # Should accept no arguments
        with self.assertRaises(TypeError):
            self.index.get_num_vectors("unexpected")

    def test_14_encrypted_index_get(self):
        """Test Collection.get() with exact response validation."""
        ids_to_get = ["0", "5", "9"]

        # Test with default include parameter
        results = self.index.get(ids_to_get)

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 3)

        # Each result should have exact keys based on default include
        for result in results:
            self.assertIsInstance(result, dict)
            # Default include is ("vector", "document", "metadata"); the text
            # comes back under the deprecated key "contents" too.
            validate_exact_keys(
                result,
                {"id", "vector", "metadata", "document", "contents"},
                "get() result with default include",
            )

            # Validate the data matches what we upserted
            id_val = result["id"]
            id_int = int(id_val)

            # Check vector dimensions and type
            self.assertIsInstance(result["vector"], (list, np.ndarray))
            vector = (
                np.array(result["vector"])
                if isinstance(result["vector"], list)
                else result["vector"]
            )
            self.assertEqual(
                len(vector),
                self.dimension,
                f"Vector dimension mismatch for ID {id_val}",
            )

            # If the ID > 10, it was upserted without metadata/content
            if id_int >= 10:
                self.assertIsNone(
                    result.get("metadata"), f"Metadata for ID {id_val} should be None"
                )
                self.assertIsNone(
                    result.get("document"), f"Document for ID {id_val} should be None"
                )
                continue

            # Check metadata matches
            self.assertIsInstance(result["metadata"], dict)
            expected_metadata = self.test_metadata[id_int % len(self.test_metadata)]
            self.assertEqual(
                result["metadata"],
                expected_metadata,
                f"Metadata for ID {id_val} doesn't match upserted data",
            )

            # Check contents format (should be string, even if we uploaded bytes)
            self.assertIsInstance(result["document"], str)
            self.assertEqual(result["contents"], result["document"])
            # Contents may be base64 encoded or decoded depending on server handling

        # Test with specific include parameter
        results = self.index.get(ids_to_get, include=["metadata"])

        for result in results:
            validate_exact_keys(
                result, {"id", "metadata"}, "get() result with include=['metadata']"
            )

        # Test with only IDs
        results = self.index.get(ids_to_get, include=[])

        for result in results:
            validate_exact_keys(result, {"id"}, "get() result with include=[]")

    def test_15_encrypted_index_query(self):
        """Test Collection.query() with exact response validation."""
        query_vector = self.test_vectors[0]

        # Test query requesting distance and metadata explicitly.
        # Default include (no arg) returns only id; covered separately in the
        # default-include test below.
        results = self.index.query(
            query_vectors=[query_vector], include=["distance", "metadata"]
        )

        self.assertIsInstance(results, list)
        # Single query returns flat list of results
        self.assertGreater(len(results), 0, "Query should return at least one result")

        # Check exact structure with include=['distance', 'metadata']
        for result in results:
            self.assertIsInstance(result, dict)
            validate_exact_keys(
                result,
                {"id", "distance", "metadata"},
                "query() result with include=['distance', 'metadata']",
            )

            # Validate result data
            self.assertIsInstance(result["id"], str)
            self.assertIsInstance(result["distance"], (int, float))
            self.assertGreaterEqual(
                result["distance"], 0, "Distance should be non-negative"
            )

            # If querying with same vector that was upserted, check for exact match
            if result["id"] == "0":  # ID 0 corresponds to test_vectors[0]
                self.assertAlmostEqual(
                    result["distance"],
                    0.0,
                    places=5,
                    msg="Distance should be ~0 for exact match",
                )

            # Check metadata format and content
            self.assertIsInstance(result["metadata"], dict)
            id_int = int(result["id"])
            if id_int < len(self.test_metadata):
                expected_metadata = self.test_metadata[id_int]
                self.assertEqual(
                    result["metadata"],
                    expected_metadata,
                    f"Metadata for ID {result['id']} doesn't match upserted data",
                )

        # Test with include=["distance", "metadata"]
        results = self.index.query(
            query_vectors=[query_vector], top_k=5, include=["distance", "metadata"]
        )

        for result in results:
            validate_exact_keys(
                result,
                {"id", "distance", "metadata"},
                "query() result with include=['distance', 'metadata']",
            )

            # Validate metadata matches
            id_int = int(result["id"])
            if id_int < len(self.test_metadata):
                expected_metadata = self.test_metadata[id_int]
                self.assertEqual(
                    result["metadata"],
                    expected_metadata,
                    f"Metadata doesn't match for ID {result['id']}",
                )

        # Test with empty include (should only have id and distance)
        results = self.index.query(query_vectors=[query_vector], include=["distance"])

        for result in results:
            validate_exact_keys(
                result, {"id", "distance"}, "query() result with include=[]"
            )

        # Test with filters and include=['metadata']
        results = self.index.query(
            query_vectors=[query_vector],
            filters={"category": "cat_0"},
            top_k=20,
            include=["metadata"],
        )

        # Results should have id and metadata only
        for result in results:
            validate_exact_keys(
                result,
                {"id", "metadata"},
                "query() result with filters and include=['metadata']",
            )

            # All filtered results should have category="cat_0"
            self.assertEqual(
                result["metadata"]["category"],
                "cat_0",
                f"Filter not applied correctly for ID {result['id']}",
            )

        # Default include (no include arg) should return only id
        results = self.index.query(query_vectors=[query_vector], top_k=5)

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        for result in results:
            validate_exact_keys(
                result,
                {"id"},
                "query() result with default include",
            )

    def test_16_encrypted_index_query_patterns(self):
        """Test different query patterns: single vs batch queries."""
        # Test Pattern 1: Single vector as flat list -> flat list return
        single_vector = self.test_vectors[0].tolist()  # Convert to list
        results = self.index.query(
            query_vectors=single_vector, top_k=3, include=["distance"]
        )

        # Single query should return a flat list of results
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0)
        self.assertIsInstance(
            results[0], dict, "Single vector query should return flat list of dicts"
        )
        self.assertIn("id", results[0])
        self.assertIn("distance", results[0])

        # Test Pattern 2: Single vector in nested list -> flat list return (API update)
        single_vector_nested = [self.test_vectors[1].tolist()]
        results = self.index.query(
            query_vectors=single_vector_nested, top_k=3, include=["distance"]
        )

        # Single query now returns flat list of results directly
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "Should have results for single query")
        self.assertIsInstance(
            results[0], dict, "Single query should return flat list of dicts"
        )
        self.assertIn("id", results[0])
        self.assertIn("distance", results[0])

        # Test Pattern 3: Multiple vectors -> multiple result lists
        multiple_vectors = [
            self.test_vectors[2].tolist(),
            self.test_vectors[3].tolist(),
            self.test_vectors[4].tolist(),
        ]
        results = self.index.query(
            query_vectors=multiple_vectors,
            top_k=2,
            include=["distance", "metadata"],
        )

        # Should return list of lists, one for each query
        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 3, "Should have 3 result lists for 3 queries")

        for i, query_results in enumerate(results):
            self.assertIsInstance(
                query_results, list, f"Query {i} should return a list"
            )
            self.assertLessEqual(
                len(query_results),
                2,
                f"Query {i} should return at most top_k=2 results",
            )

            for result in query_results:
                self.assertIsInstance(result, dict)
                validate_exact_keys(
                    result,
                    {"id", "distance", "metadata"},
                    f"Query {i} result structure",
                )

        # Test Pattern 4: Numpy array input (2D array)
        numpy_batch = np.array([self.test_vectors[5], self.test_vectors[6]])
        results = self.index.query(query_vectors=numpy_batch, top_k=4)

        self.assertIsInstance(results, list)
        self.assertEqual(
            len(results), 2, "Should have 2 result lists for 2D numpy array"
        )

        for i, query_results in enumerate(results):
            self.assertIsInstance(query_results, list)
            self.assertLessEqual(
                len(query_results),
                4,
                f"Query {i} should return at most top_k=4 results",
            )

        # Test Pattern 5: Single numpy vector (1D array)
        numpy_single = self.test_vectors[7]
        results = self.index.query(query_vectors=numpy_single, top_k=5)

        # Single numpy vector should return flat list
        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "numpy query returned nothing")
        self.assertIsInstance(
            results[0], dict, "Single numpy vector should return flat list of dicts"
        )

        # Verify consistency: same query vector should return same top result
        query_vec = self.test_vectors[8]
        results1 = self.index.query(query_vectors=query_vec, top_k=1)
        results2 = self.index.query(query_vectors=query_vec, top_k=1)

        self.assertGreater(len(results1), 0, "repeated query returned nothing")
        self.assertGreater(len(results2), 0, "repeated query returned nothing")
        self.assertEqual(
            results1[0]["id"],
            results2[0]["id"],
            "Same query should return same top result",
        )

        # Test Pattern 6: Text-based query with query_contents
        # Single text query (returns flat list directly)
        text_query = "test content for similarity search"
        results = self.index.query(
            query_document=text_query, top_k=3, include=["distance", "metadata"]
        )

        # Should return flat list for single text query
        self.assertIsInstance(results, list)
        # The index carries an embedding model, so a text query must match
        # something. Without this a service returning [] for every text query
        # would satisfy the shape checks below.
        self.assertGreater(len(results), 0, "query_contents returned nothing")
        self.assertIsInstance(
            results[0], dict, "Text query should return flat list of dicts"
        )
        self.assertIn("id", results[0])
        self.assertIn("distance", results[0])
        self.assertIn("metadata", results[0])

        # Test text query with specific include parameter
        results = self.index.query(
            query_document="another test query",
            top_k=5,
            include=["distance", "metadata"],
        )

        self.assertIsInstance(results, list)
        for result in results:
            validate_exact_keys(
                result,
                {"id", "distance", "metadata"},
                "Text query result with include=['distance', 'metadata']",
            )

        # Test text query with filters
        results = self.index.query(
            query_document="search for specific category",
            top_k=10,
            filters={"category": "cat_1"},
            include=["metadata"],
        )

        # Verify all results match the filter
        for result in results:
            if "metadata" in result and result["metadata"]:
                self.assertEqual(
                    result["metadata"].get("category"),
                    "cat_1",
                    f"Filter not applied correctly for text query ID {result['id']}",
                )

    def test_17_encrypted_index_upsert_binary(self):
        """Test Collection.upsert() with binary format vectors."""
        # Generate binary vectors (raw float32 bytes)
        num_vectors = 5
        binary_items = []
        start_id = 100  # Use IDs that don't conflict with existing tests

        for i in range(num_vectors):
            vector = np.random.rand(self.dimension).astype(np.float32)
            binary_items.append(
                {
                    "id": str(start_id + i),
                    "vector": vector,  # numpy array (will be serialized as binary)
                    "metadata": {"binary_test": True, "index": i},
                }
            )

        # Test upsert with numpy arrays (binary format)
        result = self.index.upsert(binary_items)
        self.assertIsNone(result, "upsert must return None")

        wait_for_ids(self.index, [str(start_id + i) for i in range(num_vectors)])

        # Verify the vectors were upserted correctly
        ids_to_check = [str(start_id + i) for i in range(num_vectors)]
        results = self.index.get(ids_to_check, include=["vector", "metadata"])

        self.assertEqual(len(results), num_vectors)
        for i, result in enumerate(results):
            self.assertEqual(result["id"], str(start_id + i))
            self.assertIsInstance(result["vector"], (list, np.ndarray))
            self.assertEqual(len(result["vector"]), self.dimension)
            self.assertEqual(result["metadata"]["binary_test"], True)
            self.assertEqual(result["metadata"]["index"], i)

    def test_18_encrypted_index_query_binary(self):
        """Test Collection.query() with binary format query vectors."""
        # Test with numpy array (binary format)
        query_vector = np.random.rand(self.dimension).astype(np.float32)

        # Single binary query
        results = self.index.query(
            query_vectors=query_vector, top_k=5, include=["distance"]
        )

        self.assertIsInstance(results, list)
        self.assertGreater(len(results), 0, "Binary query should return results")

        for result in results:
            self.assertIsInstance(result, dict)
            self.assertIn("id", result)
            self.assertIn("distance", result)
            self.assertIsInstance(result["distance"], (int, float))
            self.assertGreaterEqual(result["distance"], 0)

        # Batch binary query with 2D numpy array
        batch_vectors = np.random.rand(3, self.dimension).astype(np.float32)
        results = self.index.query(
            query_vectors=batch_vectors, top_k=3, include=["distance"]
        )

        self.assertIsInstance(results, list)
        self.assertEqual(len(results), 3, "Should have 3 result lists for batch query")

        for i, query_results in enumerate(results):
            self.assertIsInstance(query_results, list)
            self.assertLessEqual(len(query_results), 3)
            for result in query_results:
                self.assertIn("id", result)
                self.assertIn("distance", result)

        # Test binary query with filters
        query_vector = np.random.rand(self.dimension).astype(np.float32)
        results = self.index.query(
            query_vectors=query_vector,
            top_k=10,
            filters={"binary_test": True},
            include=["metadata"],
        )

        # Results should only include vectors from binary upsert test
        for result in results:
            if result.get("metadata"):
                self.assertEqual(
                    result["metadata"].get("binary_test"),
                    True,
                    "Filter should only return binary test vectors",
                )

    def test_19_encrypted_index_train(self):
        """Test Collection.train() parameter validation."""
        # Test with no arguments (should use documented defaults)
        result = self.index.train()
        self.assertIsNone(result, "train must return None")

        # Test with all keyword arguments (matching documented parameters)
        result = self.index.train(
            n_lists=10,
            batch_size=512,  # Different from default 2048
            max_iters=50,  # Different from default 100
            tolerance=1e-5,  # Different from default 1e-6
            max_memory=0,
        )
        self.assertIsNone(result, "train must return None")

        # Test with only some parameters (others should use defaults)
        result = self.index.train(n_lists=5, batch_size=1024)
        self.assertIsNone(result, "train must return None")

    def test_20_encrypted_index_delete(self):
        """Test Collection.delete() exact behavior."""
        ids_to_delete = ["0", "5"]

        # Must accept ids parameter
        result = self.index.delete(ids=ids_to_delete)
        self.assertIsNone(result, "delete must return None")

        # Test positional
        result = self.index.delete(["9"])
        self.assertIsNone(result, "delete must return None")

        wait_until_gone(self.index, ["9"])

        # Verify deletion worked
        remaining = self.index.list_ids()
        for deleted_id in ["0", "5", "9"]:
            self.assertNotIn(deleted_id, remaining)

    def test_21_client_load_index(self):
        """Test Client.load_collection() exact behavior."""
        # Test positional arguments
        loaded = self.client.load_collection(self.collection_name, self.index_key)
        self.assertIsInstance(loaded, cyborgdb.Collection)

        # Test keyword arguments
        loaded = self.client.load_collection(
            collection_name=self.collection_name, encryption_key=self.index_key
        )
        self.assertIsInstance(loaded, cyborgdb.Collection)

        # Verify properties match
        self.assertEqual(loaded.collection_name, self.collection_name)

        # Test that extra arguments are rejected
        with self.assertRaises(TypeError):
            self.client.load_collection(
                self.collection_name, self.index_key, "unexpected_arg"
            )

    def test_22_encrypted_index_delete_index(self):
        """Test Collection.delete_collection() exact behavior."""
        # Should accept no arguments
        result = self.index.delete_collection()
        self.assertIsNone(result, "delete_index must return None")

        wait_for(
            lambda: self.collection_name not in self.client.list_collections(),
            f"{self.collection_name} disappears from list_indexes",
        )

        # Verify deletion
        indexes = self.client.list_collections()
        self.assertNotIn(self.collection_name, indexes)

        # Clear reference
        self.__class__.index = None


class TestSDKConstructionOffline(unittest.TestCase):
    """SDK-side construction and validation tests that do not require a live
    cyborgdb-service. These exercise the new optional-key / KMS paths added
    when the service moved to per-index KMS routing."""

    def setUp(self):
        # Client.__init__ does not make any network calls; it only configures
        # the underlying api_client. Safe to instantiate without a server.
        self.client = cyborgdb.Client(
            base_url="http://localhost:8000", api_key="offline-test-key"
        )

    def test_create_index_requires_key_or_kms_name(self):
        """create_collection must raise ValueError when both encryption_key and kms_name are absent."""
        with self.assertRaises(ValueError) as ctx:
            self.client.create_collection(collection_name="x")
        self.assertIn("encryption_key", str(ctx.exception))
        self.assertIn("kms_name", str(ctx.exception))

    def test_create_index_request_serializes_kms_name(self):
        """CreateCollectionRequest with kms_name only must omit index_key from the
        outgoing payload and include kms_name."""
        req = CreateCollectionRequest(collection_name="x", kms_name="vendor-slot")
        payload = req.to_dict()

        self.assertEqual(payload["collection_name"], "x")
        self.assertEqual(payload["kms_name"], "vendor-slot")
        # index_key was not set, so it should be absent (exclude_none) from the
        # serialized payload — the service treats absence as "KMS-resolved."
        self.assertNotIn("encryption_key", payload)

    def test_create_index_request_serializes_both_key_and_kms_name(self):
        """provider:none mixed mode: both index_key and kms_name are present
        on the wire. The SDK must serialize both — index_key as 64-char hex,
        kms_name as the slot name — and not drop either."""
        key_hex = "ab" * 32
        req = CreateCollectionRequest(
            collection_name="x", encryption_key=key_hex, kms_name="plain"
        )
        payload = req.to_dict()

        self.assertEqual(payload["collection_name"], "x")
        self.assertEqual(payload["encryption_key"], key_hex)
        self.assertEqual(payload["kms_name"], "plain")

    def test_create_index_forwards_both_key_and_kms_name(self):
        """The SDK must NOT pre-emptively reject index_key + kms_name together.
        That combination is valid for provider:none slots; whether it's
        accepted or 400'd is the service's call, not the client's. We assert
        create_index forwards both fields untouched instead of raising."""
        key = cyborgdb.Client.generate_key()
        captured = {}

        def fake_create(create_collection_request, **kwargs):
            captured["req"] = create_collection_request

        self.client.api.collections.create_collection = fake_create

        index = self.client.create_collection(
            collection_name="x", encryption_key=key, kms_name="plain", dimension=8
        )
        self.assertIsInstance(index, cyborgdb.Collection)

        payload = captured["req"].to_dict()
        self.assertEqual(payload["kms_name"], "plain")
        self.assertEqual(len(payload["encryption_key"]), 64)  # 32-byte key as hex

    def test_index_name_readable_on_keyless_index(self):
        """Collection.collection_name must be publicly readable for KMS-backed
        (keyless) indexes — callers rely on it after load_index(name)."""
        idx = cyborgdb.Collection(
            collection_name="kms-index",
            encryption_key=None,
            api=self.client.api,
            api_client=self.client.api_client,
        )
        self.assertEqual(idx.collection_name, "kms-index")

    def test_load_index_without_key_builds_keyless_request(self):
        """CollectionOperationRequest must accept an absent index_key for the
        KMS-backed load path, and the serialized payload must omit it."""
        req = CollectionOperationRequest(collection_name="x")
        payload = req.to_dict()

        self.assertEqual(payload["collection_name"], "x")
        self.assertNotIn("encryption_key", payload)

    def test_load_index_explicit_none_matches_omitted(self):
        """Client.load_collection(name, None) must behave the same as load_index(name).
        Internally we pass encryption_key=None into Collection; the offline check
        here is that the explicit-None path doesn't trip key-length validation."""
        try:
            self.client.load_collection("x", None)
        except ValueError as e:
            # Server reachable: load_index wraps the describe ApiException
            # (401/404/etc.) as ValueError. The only client-side regression
            # we guard against is a key-length check firing on None.
            self.assertNotIn("32-byte", str(e))
        except urllib3.exceptions.HTTPError:
            pass  # server unreachable (no live service) — not a key-path bug

    def test_encrypted_index_handles_none_key(self):
        """Collection constructed without a key (KMS-backed) must not crash
        on _key_to_hex(); the request models must then receive encryption_key=None."""
        idx = cyborgdb.Collection(
            collection_name="x",
            encryption_key=None,
            api=self.client.api,
            api_client=self.client.api_client,
        )
        self.assertIsNone(idx._key_to_hex())

        # Explicitly-set None pydantic field serializes as null (distinct from
        # omission); the service treats both as "no key, resolve via KMS."
        req = CollectionOperationRequest(
            collection_name=idx.collection_name, encryption_key=idx._key_to_hex()
        )
        payload = req.to_dict()
        self.assertEqual(payload["collection_name"], "x")
        self.assertIsNone(payload.get("encryption_key"))

    def test_client_constructs_without_api_key(self):
        """Client.__init__ must accept an absent api_key so the SDK can talk to
        a service running with auth disabled (no ``CYBORGDB_ROOT_API_KEY``).
        The constructed client must not register an X-API-Key header, and
        ``_request_headers`` must omit the key entirely rather than send an
        empty string or KeyError on a missing config entry."""
        client = cyborgdb.Client(base_url="http://localhost:8000")

        self.assertNotIn("X-API-Key", client.api_client.default_headers)

        headers = client._request_headers()
        self.assertNotIn("X-API-Key", headers)
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["Accept"], "application/json")

    def test_client_request_headers_includes_api_key_when_set(self):
        """When an api_key is provided, _request_headers must include it as the
        X-API-Key header so authenticated services keep working."""
        headers = self.client._request_headers()
        self.assertEqual(headers["X-API-Key"], "offline-test-key")

    def test_all_data_plane_requests_accept_none_key(self):
        """Every data-plane request model the SDK constructs must accept
        ``encryption_key=None`` so KMS-backed indexes can use them without an SDK
        key. Regression risk: if the openapi regen changed `index_key` back
        to required on any of these, the SDK breaks at runtime, not at type-
        check time."""
        models_and_kwargs = [
            (
                QueryRequest,
                {"index_name": "x", "query_vectors": QueryRequestQueryVectors([0.0])},
            ),
            (UpsertRequest, {"index_name": "x", "items": []}),
            (GetRequest, {"index_name": "x", "ids": ["a"]}),
            (DeleteRequest, {"index_name": "x", "ids": ["a"]}),
            (TrainRequest, {"index_name": "x"}),
            (ListIDsRequest, {"index_name": "x"}),
        ]
        for model_cls, kwargs in models_and_kwargs:
            with self.subTest(model=model_cls.__name__):
                req = model_cls(encryption_key=None, **kwargs)
                payload = req.to_dict()
                # index_key is either absent or null on the wire — both are
                # equivalent to the service's "no key" path.
                self.assertIsNone(payload.get("encryption_key"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
