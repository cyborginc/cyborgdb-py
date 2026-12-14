"""Offline tests for Client.get_training_status and its async twin."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock

from cyborgdb import AsyncClient, Client
from cyborgdb.exceptions import ServiceError
from cyborgdb.openapi_client.exceptions import ApiException
from cyborgdb.openapi_client.models import TrainingStatusResponse
from cyborgdb.openapi_client_async.exceptions import ApiException as AsyncApiException

STATUS = TrainingStatusResponse(
    training_collections=["a", "b"],
    currently_training="a",
    queued_collections=["b"],
    worker_running=True,
)

EXPECTED = {
    "training_collections": ["a", "b"],
    "queued_collections": ["b"],
    "currently_training": "a",
    "worker_running": True,
    # Deprecated names, repeating the two lists.
    "training_indexes": ["a", "b"],
    "queued_indexes": ["b"],
}


def _server_error(exception_class):
    exc = exception_class(status=500, reason="Internal Server Error")
    exc.body = json.dumps({"detail": "boom"})
    exc.headers = {}
    return exc


class TestGetTrainingStatus(unittest.TestCase):
    def test_returns_the_queue_under_both_names(self):
        client = Client("http://localhost:8000")
        client.api = MagicMock()
        client.api.collections.get_training_status.return_value = STATUS
        self.assertEqual(
            client.get_training_status(),
            EXPECTED,
        )

    def test_errors_are_typed(self):
        client = Client("http://localhost:8000")
        client.api = MagicMock()
        client.api.collections.get_training_status.side_effect = _server_error(
            ApiException
        )
        with self.assertRaises(ServiceError):
            client.get_training_status()

    def test_async_matches_the_sync_client(self):
        async def run():
            client = AsyncClient("http://localhost:8000")
            client.api = MagicMock()
            client.api.collections.get_training_status = AsyncMock(return_value=STATUS)
            try:
                return await client.get_training_status()
            finally:
                await client.close()

        self.assertEqual(
            asyncio.run(run()),
            EXPECTED,
        )

    def test_async_errors_are_typed(self):
        async def run():
            client = AsyncClient("http://localhost:8000")
            client.api = MagicMock()
            client.api.collections.get_training_status = AsyncMock(
                side_effect=_server_error(AsyncApiException)
            )
            try:
                await client.get_training_status()
            finally:
                await client.close()

        with self.assertRaises(ServiceError):
            asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
