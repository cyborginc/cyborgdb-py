"""Wire shape of the user-management calls, without a service.

The service takes the index key in the X-Index-Key header on all three user
endpoints (create, list, delete) and rejects a body ``index_key`` on create.
These tests pin that through the generated serializers, sync and async, and
through the SDK methods that call them.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from cyborgdb import AsyncEncryptedIndex, EncryptedIndex
from cyborgdb.openapi_client import ApiClient, Configuration, DefaultApi
from cyborgdb.openapi_client.models import CreateUserRequest, CreateUserResponse
from cyborgdb.openapi_client_async import ApiClient as AsyncApiClient
from cyborgdb.openapi_client_async import Configuration as AsyncConfiguration
from cyborgdb.openapi_client_async import DefaultApi as AsyncDefaultApi
from cyborgdb.openapi_client_async.models import (
    CreateUserRequest as AsyncCreateUserRequest,
)

KEY = bytes(range(32))
KEY_HEX = KEY.hex()


def _serializers():
    sync_api = DefaultApi(ApiClient(Configuration(host="http://svc")))
    async_api = AsyncDefaultApi(AsyncApiClient(AsyncConfiguration(host="http://svc")))
    return [
        ("sync", sync_api, CreateUserRequest),
        ("async", async_api, AsyncCreateUserRequest),
    ]


def _body(body):
    """The serialized body as a dict, whatever form the client left it in."""
    if isinstance(body, (bytes, str)):
        return json.loads(body)
    return body


@pytest.mark.parametrize("name,api,request_model", _serializers())
def test_create_user_sends_the_key_as_a_header(name, api, request_model):
    method, url, headers, body, _ = api._create_user_serialize(
        "idx", request_model(permissions=["read"]), KEY_HEX, None, None, None, 0
    )
    assert method == "POST"
    assert url.endswith("/v1/indexes/idx/users")
    assert headers.get("X-Index-Key") == KEY_HEX
    assert _body(body) == {"permissions": ["read"]}


@pytest.mark.parametrize("name,api,request_model", _serializers())
def test_create_user_omits_the_header_without_a_key(name, api, request_model):
    _, _, headers, body, _ = api._create_user_serialize(
        "idx", request_model(permissions=["read"]), None, None, None, None, 0
    )
    assert "X-Index-Key" not in headers
    assert "index_key" not in _body(body)


@pytest.mark.parametrize("name,api,_model", _serializers())
def test_list_and_delete_send_the_key_the_same_way(name, api, _model):
    _, _, list_headers, _, _ = api._list_users_serialize(
        "idx", KEY_HEX, None, None, None, 0
    )
    _, _, delete_headers, _, _ = api._delete_user_serialize(
        "idx", "ab", KEY_HEX, None, None, None, 0
    )
    assert list_headers.get("X-Index-Key") == KEY_HEX
    assert delete_headers.get("X-Index-Key") == KEY_HEX


def test_request_model_has_no_index_key_field():
    assert "index_key" not in CreateUserRequest.model_fields
    assert "index_key" not in AsyncCreateUserRequest.model_fields


def _api_client():
    api_client = MagicMock()
    api_client.configuration.api_key = {}
    return api_client


@pytest.mark.parametrize("key,header", [(KEY, KEY_HEX), (None, None)])
def test_sdk_create_user_passes_the_key_as_x_index_key(key, header):
    api = MagicMock()
    api.create_user.return_value = CreateUserResponse(user_id="u", api_key="cdbk_x")
    index = EncryptedIndex("idx", key, api, _api_client())

    assert index.create_user(["read"]) == {"user_id": "u", "api_key": "cdbk_x"}

    kwargs = api.create_user.call_args.kwargs
    assert kwargs["x_index_key"] == header
    assert kwargs["create_user_request"].to_dict() == {"permissions": ["read"]}


@pytest.mark.parametrize("key,header", [(KEY, KEY_HEX), (None, None)])
def test_async_sdk_create_user_passes_the_key_as_x_index_key(key, header):
    api = MagicMock()
    api.create_user = AsyncMock(
        return_value=CreateUserResponse(user_id="u", api_key="cdbk_x")
    )
    api_client = _api_client()
    api_client.close = AsyncMock()
    index = AsyncEncryptedIndex("idx", key, api, api_client)

    result = asyncio.run(index.create_user(["read"]))

    assert result == {"user_id": "u", "api_key": "cdbk_x"}
    kwargs = api.create_user.call_args.kwargs
    assert kwargs["x_index_key"] == header
    assert kwargs["create_user_request"].to_dict() == {"permissions": ["read"]}


def test_sync_client_does_not_follow_redirects_with_the_key():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from cyborgdb import Client
    from cyborgdb.openapi_client.exceptions import ApiException

    seen = []

    class Target(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(dict(self.headers))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    target = HTTPServer(("127.0.0.1", 0), Target)

    class Origin(BaseHTTPRequestHandler):
        def do_POST(self):
            # A fixed target, not built from the request path, as in the Go and
            # JS redirect tests.
            self.send_response(307)
            self.send_header(
                "Location",
                f"http://localhost:{target.server_port}/v1/indexes/idx/users",
            )
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    origin = HTTPServer(("127.0.0.1", 0), Origin)
    for server in (origin, target):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = Client(f"http://127.0.0.1:{origin.server_port}", api_key="k")
        with pytest.raises(ApiException) as err:
            client.api.create_user(
                "idx", CreateUserRequest(permissions=["read"]), x_index_key=KEY_HEX
            )
        assert err.value.status == 307
        assert seen == []
    finally:
        origin.shutdown()
        target.shutdown()
