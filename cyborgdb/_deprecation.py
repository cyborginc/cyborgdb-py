"""Deprecated names: the v0.19 renames (index → collection, index_key →
encryption_key, contents → document) keep every old name working, with a
``DeprecationWarning`` naming its replacement. The old names will be removed
in a future release."""

import warnings
from typing import Any, Callable, Dict, Optional, Tuple, Type

from cyborgdb.exceptions import ValidationError


def warn_deprecated(old: str, new: str, stacklevel: int = 3) -> None:
    """Warn that ``old`` is deprecated in favour of ``new``.

    ``stacklevel`` defaults to the caller of the function that calls this, so
    the warning points at user code."""
    warnings.warn(
        f"{old} is deprecated and will be removed in a future release; use {new} instead",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def deprecated_module_getattr(
    module_name: str, names: Dict[str, Tuple[str, Any]]
) -> Callable[[str], Any]:
    """A module ``__getattr__`` serving deprecated names: ``names`` maps each
    old name to ``(new_name, value)``. Reading one warns, pointing at the
    reader, and returns the value; any other name is an AttributeError."""

    def __getattr__(name: str) -> Any:
        if name in names:
            new_name, value = names[name]
            warn_deprecated(name, new_name)
            return value
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    return __getattr__


def renamed_argument(
    new_name: str,
    new_value: Any,
    old_name: str,
    old_value: Any,
    stacklevel: int = 4,
) -> Optional[Any]:
    """The value of an argument that has a deprecated name.

    Passing the old name warns; passing both is a ``ValidationError``, even
    with equal values, as the service does for its own renamed fields. An
    argument that is ``None`` counts as not passed."""
    if old_value is None:
        return new_value
    if new_value is not None:
        raise ValidationError(
            f"{old_name} is the deprecated name for {new_name}; pass only {new_name}"
        )
    warn_deprecated(old_name, new_name, stacklevel=stacklevel)
    return old_value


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


def legacy_create_request(base: Type) -> Type:
    """The deprecated ``CreateIndexRequest``: ``base`` (a generated
    ``CreateCollectionRequest``, sync or async) that also takes the pre-v0.19
    field names, both when constructed and through ``from_dict``."""

    class CreateIndexRequest(base):
        def __init__(self, **data: Any) -> None:
            super().__init__(**_legacy_create_fields(data))

        @classmethod
        def from_dict(cls, obj: Optional[Dict[str, Any]]):
            if isinstance(obj, dict):
                obj = _legacy_create_fields(obj)
            return super().from_dict(obj)

    return CreateIndexRequest
