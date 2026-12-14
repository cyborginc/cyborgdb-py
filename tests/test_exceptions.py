"""Conformance tests for the typed exception taxonomy"""

import json
import unittest

import pydantic
import urllib3.exceptions

import cyborgdb
from cyborgdb.exceptions import (
    AuthenticationError,
    ConflictError,
    CyborgDBError,
    NotFoundError,
    RateLimitError,
    ServiceError,
    TransportError,
    ValidationError,
    _ArgumentTypeError,
    translate_api_error,
)
from cyborgdb.openapi_client.exceptions import ApiException

# status -> (class, retryable).
TAXONOMY = [
    (400, ValidationError, False),
    (422, ValidationError, False),
    (401, AuthenticationError, False),
    (403, AuthenticationError, False),
    (404, NotFoundError, False),
    (409, ConflictError, False),
    (429, RateLimitError, True),
    (500, ServiceError, True),
    (502, ServiceError, True),
    (503, ServiceError, True),
    (504, ServiceError, True),
]

# Concept name -> class, for the public-surface checks.
CONCEPTS = {
    "ValidationError": ValidationError,
    "AuthenticationError": AuthenticationError,
    "NotFoundError": NotFoundError,
    "ConflictError": ConflictError,
    "RateLimitError": RateLimitError,
    "ServiceError": ServiceError,
    "TransportError": TransportError,
}


def _api_exception(status, detail="synthetic failure", headers=None, **body):
    """Build an ApiException the way the generated client would."""
    exc = ApiException(status=status, reason="synthetic")
    exc.body = json.dumps({"status_code": status, "detail": detail, **body})
    exc.headers = headers if headers is not None else {"X-Request-Id": "req-abc123"}
    return exc


class TestStatusMapping(unittest.TestCase):
    """Every status the taxonomy names produces its type and retryability."""

    def test_status_mapping(self):
        for status, expected, retryable in TAXONOMY:
            with self.subTest(status=status):
                result = translate_api_error(_api_exception(status), "op failed")
                self.assertIsInstance(result, expected)
                self.assertEqual(result.retryable, retryable)
                self.assertEqual(result.status_code, status)


class TestTranslation(unittest.TestCase):
    def test_populates_context_fields(self):
        exc = _api_exception(
            503, headers={"X-Request-Id": "req-abc123", "Retry-After": "2.5"}
        )
        result = translate_api_error(exc, "op failed")
        self.assertIsInstance(result, ServiceError)
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.request_id, "req-abc123")
        self.assertEqual(result.detail, "synthetic failure")
        self.assertEqual(result.retry_after, 2.5)
        self.assertTrue(result.retryable)

    def test_every_type_subclasses_the_base(self):
        for name, cls in CONCEPTS.items():
            with self.subTest(concept=name):
                self.assertTrue(issubclass(cls, CyborgDBError))

    def test_network_failures_become_transport_errors(self):
        for exc in (
            urllib3.exceptions.TimeoutError("timed out"),
            urllib3.exceptions.NewConnectionError(None, "connection refused"),
            urllib3.exceptions.ProtocolError("connection aborted"),
        ):
            with self.subTest(exc=type(exc).__name__):
                result = translate_api_error(exc, "op failed")
                self.assertIsInstance(result, TransportError)
                self.assertIsNone(result.status_code)
                self.assertTrue(result.retryable)

    def test_unnamed_status_is_the_base_error(self):
        for status in (405, 413, 418):
            with self.subTest(status=status):
                result = translate_api_error(_api_exception(status), "op failed")
                self.assertIs(type(result), CyborgDBError)
                self.assertEqual(result.status_code, status)
                self.assertEqual(result.request_id, "req-abc123")
                self.assertFalse(result.retryable)

    def test_argument_type_errors_stay_type_errors(self):
        exc = _ArgumentTypeError("bad arg")
        self.assertIsInstance(exc, ValidationError)
        self.assertIsInstance(exc, TypeError)
        self.assertIsNone(exc.status_code)

    def test_non_api_exceptions_pass_through(self):
        original = KeyError("unrelated")
        self.assertIs(translate_api_error(original, "op failed"), original)

    def test_missing_headers_do_not_raise(self):
        exc = ApiException(status=500, reason="synthetic")
        result = translate_api_error(exc, "op failed")
        self.assertIsInstance(result, ServiceError)
        self.assertIsNone(result.request_id)
        self.assertIsNone(result.retry_after)


class TestKinds(unittest.TestCase):
    def test_service_kind_is_carried(self):
        for status, kind, expected in (
            (401, "wrong_key", AuthenticationError),
            (401, "unauthenticated", AuthenticationError),
            (403, "quota_exceeded", AuthenticationError),
            (403, "permission_denied", AuthenticationError),
            (400, "failed_precondition", ValidationError),
            (500, "data_loss", ServiceError),
        ):
            with self.subTest(kind=kind):
                result = translate_api_error(
                    _api_exception(status, kind=kind), "op failed"
                )
                self.assertIsInstance(result, expected)
                self.assertEqual(result.kind, kind)

    def test_unknown_kind_is_passed_through(self):
        result = translate_api_error(
            _api_exception(400, kind="some_new_kind"), "op failed"
        )
        self.assertIsInstance(result, ValidationError)
        self.assertEqual(result.kind, "some_new_kind")

    def test_kind_falls_back_to_the_status(self):
        for status, kind in (
            (400, "invalid_argument"),
            (401, "unauthenticated"),
            (403, "permission_denied"),
            (404, "not_found"),
            (405, "invalid_argument"),
            (409, "already_exists"),
            (422, "invalid_argument"),
            (429, "rate_limited"),
            (500, "internal"),
            (503, "unavailable"),
        ):
            with self.subTest(status=status):
                result = translate_api_error(_api_exception(status), "op failed")
                self.assertEqual(result.kind, kind)

    def test_kind_without_a_json_body(self):
        exc = ApiException(status=503, reason="synthetic")
        exc.body = "Service Unavailable"
        result = translate_api_error(exc, "op failed")
        self.assertEqual(result.kind, "unavailable")
        self.assertEqual(result.detail, "Service Unavailable")

    def test_field_errors_are_carried(self):
        field_errors = [
            {
                "field": "body.items.0.vector",
                "message": "Field required",
                "type": "missing",
            }
        ]
        result = translate_api_error(
            _api_exception(422, kind="invalid_argument", errors=field_errors),
            "op failed",
        )
        self.assertEqual(result.errors, field_errors)

    def test_field_errors_absent_by_default(self):
        result = translate_api_error(_api_exception(404, kind="not_found"), "op")
        self.assertIsNone(result.errors)

    def test_field_errors_none_when_no_usable_entries(self):
        for errors in ([], ["something"]):
            with self.subTest(errors=errors):
                result = translate_api_error(
                    _api_exception(422, kind="invalid_argument", errors=errors),
                    "op failed",
                )
                self.assertIsNone(result.errors)

    def test_errors_raised_by_the_sdk_have_kinds(self):
        self.assertEqual(ValidationError("bad").kind, "invalid_argument")
        self.assertEqual(_ArgumentTypeError("bad").kind, "invalid_argument")
        result = translate_api_error(
            urllib3.exceptions.TimeoutError("timed out"), "op failed"
        )
        self.assertEqual(result.kind, "transport")
        self.assertIsNone(result.errors)


class TestPydanticTranslation(unittest.TestCase):
    """Arguments the generated request models reject must surface as this
    SDK's ValidationError (kind invalid_argument), never as a bare pydantic
    error the caller would classify as internal."""

    class _Model(pydantic.BaseModel):
        filters: dict

    def _pydantic_error(self):
        try:
            self._Model(filters="not a dict")
        except pydantic.ValidationError as exc:
            return exc

    def test_becomes_the_sdk_validation_error(self):
        result = translate_api_error(self._pydantic_error(), "Query failed")
        self.assertIsInstance(result, ValidationError)
        self.assertEqual(result.kind, "invalid_argument")
        self.assertIsNone(result.status_code)
        self.assertFalse(result.retryable)
        self.assertIn("Query failed", str(result))

    def test_field_errors_are_carried(self):
        result = translate_api_error(self._pydantic_error(), "op failed")
        self.assertEqual(
            result.errors,
            [
                {
                    "field": "filters",
                    "message": "Input should be a valid dictionary",
                    "type": "dict_type",
                }
            ],
        )

    def test_rejected_values_are_scrubbed(self):
        # What the caller passed is confidential and must not be echoed.
        try:
            self._Model(filters="TOP-SECRET-VALUE")
        except pydantic.ValidationError as exc:
            result = translate_api_error(exc, "op failed")
        self.assertNotIn("TOP-SECRET-VALUE", str(result))
        self.assertNotIn("TOP-SECRET-VALUE", result.detail)
        for error in result.errors:
            self.assertNotIn("TOP-SECRET-VALUE", error["message"])

    def test_values_embedded_by_anyof_validators_are_scrubbed(self):
        # The generated anyOf validators (e.g. QueryRequestQueryVectors) embed
        # the rejected value inside msg itself, so the scrub must reach into
        # messages.
        from cyborgdb.openapi_client.models import QueryRequestQueryVectors

        try:
            QueryRequestQueryVectors("4111111111111111")
        except pydantic.ValidationError as exc:
            result = translate_api_error(exc, "op failed")
        self.assertNotIn("4111111111111111", str(result))
        self.assertNotIn("4111111111111111", result.detail)
        self.assertIn("<redacted>", result.errors[0]["message"])

    def test_user_supplied_dict_keys_are_redacted_from_fields(self):
        # metadata_schema keys are user data and must not reach loc-derived
        # fields; the model's own field names stay.
        from cyborgdb.openapi_client.models import CreateCollectionRequest

        try:
            CreateCollectionRequest(
                collection_name="i",
                encryption_key="00" * 32,
                metadata_schema={"SECRET-FIELD": {"filterable": object()}},
            )
        except pydantic.ValidationError as exc:
            result = translate_api_error(exc, "op failed")
        self.assertEqual(result.errors[0]["field"], "metadata_schema.<key>.filterable")
        self.assertNotIn("SECRET-FIELD", str(result))
        self.assertNotIn("SECRET-FIELD", result.detail)

    def test_response_side_dict_keys_are_redacted(self):
        # A malformed 2xx body can put user field names in loc; the response
        # error must redact them the same way the argument side does.
        from cyborgdb.exceptions import malformed_response_error
        from cyborgdb.openapi_client.models import CollectionInfo

        try:
            CollectionInfo.model_validate(
                {
                    "index_name": "i",
                    "is_trained": False,
                    "dimension": 4,
                    "metric": "euclidean",
                    "n_lists": 1,
                    "index_type": "disk_ivf",
                    "training_state": "untrained",
                    "storage_precision": "float32",
                    "metadata_schema": {"SECRET-FIELD": {"filterable": "nope"}},
                }
            )
        except pydantic.ValidationError as exc:
            result = malformed_response_error(exc, 200)
        self.assertIsInstance(result, ServiceError)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.kind, "internal")
        self.assertNotIn("SECRET-FIELD", str(result))
        self.assertNotIn("SECRET-FIELD", result.detail)
        self.assertIn("metadata_schema.<key>.filterable", result.detail)

    def test_non_pydantic_decode_error_text_stays_out_of_the_error(self):
        # A non-pydantic decode failure may quote body bytes in its text
        # (JSONDecodeError embeds the offending control character); only
        # known-safe parts may reach the ServiceError.
        from cyborgdb.exceptions import malformed_response_error

        try:
            json.loads('"\x01SECRET"')
        except ValueError as exc:
            result = malformed_response_error(exc, 200)
        self.assertNotIn("\x01", str(result))
        self.assertNotIn("\x01", result.detail)
        self.assertIn("line 1", result.detail)

        result = malformed_response_error(
            ValueError("could not parse 'TOP-SECRET-VALUE' as int"), 200
        )
        self.assertNotIn("TOP-SECRET-VALUE", str(result))
        self.assertNotIn("TOP-SECRET-VALUE", result.detail)
        self.assertIn("ValueError", result.detail)

    def test_anyof_wrapper_rejections_keep_only_the_static_prefix(self):
        from cyborgdb.exceptions import malformed_response_error

        exc = ValueError(
            "No match found when deserializing the JSON string into Contents "
            "with anyOf schemas: str. Details: input_value='SECRET-VALUE'"
        )
        result = malformed_response_error(exc, 200)
        self.assertIn("No match found", result.detail)
        self.assertNotIn("SECRET-VALUE", str(result))
        self.assertNotIn("SECRET-VALUE", result.detail)

    def test_values_containing_the_input_type_delimiter_are_scrubbed(self):
        # A value containing ", input_type=" must not defeat the redaction.
        from cyborgdb.openapi_client.models import QueryRequestQueryVectors

        try:
            QueryRequestQueryVectors(["SECRET-A, input_type=x SECRET-B"])
        except pydantic.ValidationError as exc:
            result = translate_api_error(exc, "op failed")
        for secret in ("SECRET-A", "SECRET-B"):
            self.assertNotIn(secret, str(result))
            self.assertNotIn(secret, result.detail)
            for error in result.errors:
                self.assertNotIn(secret, error["message"])


class TestPublicSurface(unittest.TestCase):
    def test_importable_from_the_exceptions_module(self):
        from cyborgdb.exceptions import (  # noqa: F401
            AuthenticationError,
            ConflictError,
            CyborgDBError,
            NotFoundError,
            RateLimitError,
            ServiceError,
            TransportError,
            ValidationError,
        )

    def test_reexported_at_the_package_top_level(self):
        for name, cls in CONCEPTS.items():
            with self.subTest(concept=name):
                self.assertIs(getattr(cyborgdb, name), cls)
        self.assertIs(cyborgdb.CyborgDBError, CyborgDBError)


if __name__ == "__main__":
    unittest.main()
