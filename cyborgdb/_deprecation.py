"""Deprecated names: the v0.19 renames (index → collection, index_key →
encryption_key, contents → document) keep every old name working, with a
``DeprecationWarning`` naming its replacement. The old names will be removed
in a future release."""

import warnings
from typing import Any, Optional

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
