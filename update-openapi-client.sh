#!/usr/bin/env bash
# Regenerates cyborgdb/openapi_client (sync) and cyborgdb/openapi_client_async
# (httpx) from the cyborgdb-service contract. Run from the project root:
#
#   ./update-openapi-client.sh
#
# CI runs this and fails if it changes anything, so the committed clients
# always match the newest cyborgdb-service on the package index.
#
# Where the spec comes from, first match wins:
#   CYBORGDB_SPEC=path/to/openapi.json   a spec file, to try an unreleased contract
#   CYBORGDB_SERVICE_BIN=path            an installed cyborgdb-service binary
#   (neither)                            the newest cyborgdb-service, pre-releases
#                                        included, pip-installed into a throwaway
#                                        venv; pip must reach the CodeArtifact
#                                        index (PIP_INDEX_URL), whose dev builds
#                                        follow the service's main branch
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
GENERATED_DIRS=(cyborgdb/openapi_client cyborgdb/openapi_client_async)
# Written next to the packages, outside GENERATED_DIRS.
GENERATED_FILES=(cyborgdb/openapi_client_README.md cyborgdb/openapi_client_async_README.md)

SOURCE=""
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
    # The service starts from $data, so a relative path must be made absolute
    # first; a bare command still resolves through PATH.
    case "$bin" in
        /*) ;;
        */*) bin="$PWD/$bin" ;;
    esac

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
        # Bounded, so a service that accepts but never answers can't stall
        # the loop.
        if health="$(curl -fsS --max-time 2 "$url/v1/health" 2>/dev/null)"; then
            break
        fi
        sleep 1
    done
    if [ -z "$health" ]; then
        echo "Error: cyborgdb-service did not come up on port $port. Its log:" >&2
        cat "$log" >&2
        exit 1
    fi

    SOURCE="cyborgdb-service $(python3 -I -c 'import json, sys; print(json.loads(sys.argv[1]).get("version", "?"))' "$health")"

    curl -fsS --max-time 30 "$url/v1/openapi.json" -o "$WORK/served.json"
    kill "$SERVICE_PID" 2>/dev/null || true
    wait "$SERVICE_PID" 2>/dev/null || true
    SERVICE_PID=""
}

if [ -n "${CYBORGDB_SPEC:-}" ]; then
    echo "Spec: $CYBORGDB_SPEC (CYBORGDB_SPEC)"
    SOURCE="$CYBORGDB_SPEC"
    cp "$CYBORGDB_SPEC" "$WORK/served.json"
elif [ -n "${CYBORGDB_SERVICE_BIN:-}" ]; then
    echo "Spec: served by $CYBORGDB_SERVICE_BIN"
    fetch_spec "$CYBORGDB_SERVICE_BIN"
else
    echo "Spec: served by the newest cyborgdb-service"
    python3 -m venv "$WORK/venv"
    # Public PyPI has only releases, so without the CodeArtifact index this
    # would quietly generate from the last release's contract. An index from
    # pip's own config (pip.conf) counts as well as PIP_INDEX_URL.
    pip_config="$("$WORK/venv/bin/pip" config list 2>/dev/null || true)"
    if [ -z "${PIP_INDEX_URL:-}${PIP_EXTRA_INDEX_URL:-}" ] && [[ "$pip_config" != *index-url* ]]; then
        echo "Error: no package index is configured, so pip would install the last" >&2
        echo "cyborgdb-service release from public PyPI rather than a build of service" >&2
        echo "main. Set PIP_INDEX_URL to the CodeArtifact cyborg-dev index, or set" >&2
        echo "CYBORGDB_SPEC or CYBORGDB_SERVICE_BIN." >&2
        exit 1
    fi
    "$WORK/venv/bin/pip" install --quiet --disable-pip-version-check --pre cyborgdb-service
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
    removed = set()
    for key, value in node.items():
        if key == "examples":
            continue
        if key == "properties" and isinstance(value, dict):
            removed = {name for name, schema in value.items() if deprecated(schema)}
            value = {name: schema for name, schema in value.items() if name not in removed}
        out[key] = prune(value)
    # Drop only the requirements of properties removed here; a required name
    # with no direct property (one inherited through allOf, say) stays.
    if isinstance(out.get("required"), list):
        out["required"] = [name for name in out["required"] if name not in removed]
    return out


with open(sys.argv[1], encoding="utf-8") as f:
    spec = json.load(f)

def resolve_local(ref):
    """A local Path Item reference ("#/components/pathItems/..."), resolved so
    its operations are filtered like inline ones."""
    node = spec
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        node = node.get(part) if isinstance(node, dict) else None
    return node


paths = {}
for path, item in spec.get("paths", {}).items():
    ref = item.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/"):
        target = resolve_local(ref)
        if isinstance(target, dict):
            item = {**target, **{key: value for key, value in item.items() if key != "$ref"}}
    kept = {key: op for key, op in item.items() if not (key in HTTP_METHODS and deprecated(op))}
    # Drop a route only when it had operations and all were deprecated; a Path
    # Item with no inline operations (only a $ref, say) stays.
    had_ops = any(key in HTTP_METHODS for key in item)
    if not had_ops or any(key in HTTP_METHODS for key in kept):
        paths[path] = kept
spec["paths"] = paths

with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(prune(spec), f, indent=2, ensure_ascii=False)
PY

# Generate into an empty staging directory, so a removed schema can't leave
# its model behind, and the tracked trees are replaced only once both runs
# have succeeded.
STAGE="$WORK/generated"
mkdir -p "$STAGE"
cp .openapi-generator-ignore "$STAGE/"

generate() {
    npx --yes "$GENERATOR_CLI" generate \
        -i "$WORK/openapi.json" \
        -g python \
        -o "$STAGE" \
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
: > "$STAGE/cyborgdb/openapi_client/py.typed"

# Anything generated that isn't placed below would be lost with $WORK; fail
# instead, before any tracked file is replaced.
placed=(! -name .openapi-generator-ignore ! -path "$STAGE/.openapi-generator/*")
for dir in "${GENERATED_DIRS[@]}"; do placed+=(! -path "$STAGE/$dir/*"); done
for file in "${GENERATED_FILES[@]}"; do placed+=(! -path "$STAGE/$file"); done
unplaced="$(find "$STAGE" -type f "${placed[@]}")"
if [ -n "$unplaced" ]; then
    echo "Error: the generator wrote files this script does not place:" >&2
    echo "${unplaced//$STAGE\//}" >&2
    exit 1
fi

for dir in "${GENERATED_DIRS[@]}" .openapi-generator; do
    rm -rf "$dir"
    mv "$STAGE/$dir" "$dir"
done
for file in "${GENERATED_FILES[@]}"; do
    mv -f "$STAGE/$file" "$file"
done

echo "OpenAPI clients updated from $SOURCE."
