#!/usr/bin/env bash
# Regenerates cyborgdb/openapi_client (sync) and cyborgdb/openapi_client_async
# (httpx) from the cyborgdb-service contract. Run from the project root:
#
#   ./update-openapi-client.sh
#
# CI runs this and fails if it changes anything, so the committed clients
# always match the service version in .cyborgdb-service-version.
#
# Where the spec comes from, first match wins:
#   CYBORGDB_SPEC=path/to/openapi.json   a spec file, to try an unreleased contract
#   CYBORGDB_SERVICE_BIN=path            an installed cyborgdb-service binary
#   (neither)                            the pinned version, pip-installed into a
#                                        throwaway venv; pip must reach the
#                                        CodeArtifact index (PIP_INDEX_URL)
# A service binary is started on a free port with its own empty data directory,
# and the spec is read from GET /v1/openapi.json.
#
# Before generating, the spec is pre-processed:
#   - every `examples` key is removed: OpenAPI Generator 7.22.0 attaches the
#     wrong description to a property whose schema carries one;
#   - everything marked `deprecated: true` is removed: operations, parameters
#     and schema properties (and their `required` entries). The deprecated
#     names exist for clients built before v0.19; this client uses only the
#     current ones, and its own deprecated names are hand-written aliases.
# cyborgdb-js and cyborgdb-go pre-process the same way; keep the rules in step.
#
# Needs: python3, Node.js (npx) and Java 11+ for the generator.

set -euo pipefail

cd "$(dirname "$0")"

GENERATOR_CLI="@openapitools/openapi-generator-cli@2.44.1"  # the generator itself is pinned in openapitools.json
PIN="$(tr -d '[:space:]' < .cyborgdb-service-version)"
GENERATED_DIRS=(cyborgdb/openapi_client cyborgdb/openapi_client_async)

WORK="$(mktemp -d)"
SERVICE_PID=""
cleanup() {
    if [ -n "$SERVICE_PID" ]; then
        kill "$SERVICE_PID" 2>/dev/null || true
        wait "$SERVICE_PID" 2>/dev/null || true
    fi
    rm -rf "$WORK"
}
trap cleanup EXIT

# Starts the service binary $1 and saves the spec it serves to $WORK/served.json.
fetch_spec() {
    local bin="$1" port data log url
    port="$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
    data="$WORK/service"
    log="$WORK/service.log"
    mkdir -p "$data/disk" "$data/tmp"
    url="http://127.0.0.1:$port"

    # A clean environment, so no CYBORGDB_* setting or config file from the
    # caller's shell (a KMS registry, a root key) can change what starts.
    (cd "$data" && exec env -i PATH="$PATH" HOME="$data" TMPDIR="$data/tmp" \
        PORT="$port" CYBORGDB_DB_TYPE=disk CYBORGDB_DISK_PATH="$data/disk" \
        "$bin") > "$log" 2>&1 &
    SERVICE_PID=$!

    local health=""
    for _ in $(seq 1 60); do
        if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
            break
        fi
        if health="$(curl -fsS "$url/v1/health" 2>/dev/null)"; then
            break
        fi
        sleep 1
    done
    if [ -z "$health" ]; then
        echo "Error: cyborgdb-service did not come up on port $port. Its log:" >&2
        cat "$log" >&2
        exit 1
    fi

    local served
    served="$(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1]).get("version", ""))' "$health")"
    if [ "$served" != "$PIN" ]; then
        echo "Warning: the service reports version '$served', but .cyborgdb-service-version pins '$PIN'" >&2
        if [ -z "${CYBORGDB_SERVICE_BIN:-}" ]; then
            exit 1
        fi
    fi

    curl -fsS "$url/v1/openapi.json" -o "$WORK/served.json"
    kill "$SERVICE_PID" 2>/dev/null || true
    wait "$SERVICE_PID" 2>/dev/null || true
    SERVICE_PID=""
}

if [ -n "${CYBORGDB_SPEC:-}" ]; then
    echo "Spec: $CYBORGDB_SPEC (CYBORGDB_SPEC; the pin is not checked)"
    cp "$CYBORGDB_SPEC" "$WORK/served.json"
elif [ -n "${CYBORGDB_SERVICE_BIN:-}" ]; then
    echo "Spec: served by $CYBORGDB_SERVICE_BIN"
    fetch_spec "$CYBORGDB_SERVICE_BIN"
else
    echo "Spec: served by cyborgdb-service==$PIN"
    python3 -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" install --quiet --disable-pip-version-check "cyborgdb-service==$PIN"
    fetch_spec "$WORK/venv/bin/cyborgdb-service"
fi

python3 -I - "$WORK/served.json" "$WORK/openapi.json" <<'PY'
import json
import sys

HTTP_METHODS = {"get", "put", "post", "delete", "patch", "head", "options", "trace"}


def deprecated(node):
    return isinstance(node, dict) and node.get("deprecated") is True


def prune(node):
    """Drops examples and everything deprecated, recursively."""
    if isinstance(node, list):
        return [prune(item) for item in node if not deprecated(item)]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "examples":
            continue
        if key == "properties" and isinstance(value, dict):
            value = {name: schema for name, schema in value.items() if not deprecated(schema)}
        out[key] = prune(value)
    if isinstance(out.get("required"), list) and isinstance(out.get("properties"), dict):
        out["required"] = [name for name in out["required"] if name in out["properties"]]
    return out


with open(sys.argv[1], encoding="utf-8") as f:
    spec = json.load(f)

paths = {}
for path, item in spec.get("paths", {}).items():
    kept = {key: op for key, op in item.items() if not (key in HTTP_METHODS and deprecated(op))}
    if any(key in HTTP_METHODS for key in kept):
        paths[path] = kept
spec["paths"] = paths

with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(prune(spec), f, indent=2, ensure_ascii=False)
PY

# The generator never deletes a file it no longer produces, so start empty;
# a removed schema must not leave its model behind.
for dir in "${GENERATED_DIRS[@]}"; do
    rm -rf "$dir"
done

generate() {
    npx --yes "$GENERATOR_CLI" generate \
        -i "$WORK/openapi.json" \
        -g python \
        -o . \
        --package-name "$1" \
        --additional-properties="$2"
}

echo "Generating cyborgdb.openapi_client..."
generate cyborgdb.openapi_client generateSourceCodeOnly=true

# Same API surface over httpx, in its own package (models included) so neither
# tree needs hand edits to share anything.
echo "Generating cyborgdb.openapi_client_async..."
generate cyborgdb.openapi_client_async generateSourceCodeOnly=true,library=httpx

# Not generated: marks the sync client as typed for type checkers (PEP 561).
: > cyborgdb/openapi_client/py.typed

echo "OpenAPI clients updated from cyborgdb-service $PIN."
