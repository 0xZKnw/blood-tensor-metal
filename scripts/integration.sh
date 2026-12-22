#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BLOOD=${BLOOD:-"$HOME/.blood/bin/blood"}
REPO=${TENSOR_REPO:-"https://github.com/0xZKnw/blood-tensor.git"}
REV=${TENSOR_REV:-}

if [ ! -x "$BLOOD" ]; then
    printf 'integration: blood compiler not executable at %s\n' "$BLOOD" >&2
    exit 2
fi

TMP_BASE=${TMPDIR:-/tmp}
TMP_BASE=${TMP_BASE%/}
SCRATCH=$(mktemp -d "$TMP_BASE/blood-tensor-metal-integration.XXXXXX")
cleanup() {
    if [ -n "${SCRATCH:-}" ] && [ -d "$SCRATCH" ]; then
        case "$SCRATCH" in
            "$TMP_BASE"/blood-tensor-metal-integration.*)
                rm -rf -- "$SCRATCH"
                ;;
            *)
                printf 'integration: refusing to remove unexpected scratch path: %s\n' "$SCRATCH" >&2
                ;;
        esac
    fi
}
trap cleanup EXIT HUP INT TERM

if [ -n "${TENSOR_UPSTREAM:-}" ]; then
    UPSTREAM=$TENSOR_UPSTREAM
elif [ -z "${TENSOR_REPO:-}${TENSOR_REV:-}" ] && [ -f "$ROOT/../blood-tensor/tensor/package.blood" ] && [ -f "$ROOT/../blood-tensor/tensor/tensor.blood" ]; then
    UPSTREAM="$ROOT/../blood-tensor/tensor"
else
    if ! command -v git >/dev/null 2>&1; then
        printf 'integration: no sibling blood-tensor checkout and git is not available (set TENSOR_UPSTREAM or install git)\n' >&2
        exit 2
    fi
    if [ -z "${TENSOR_REPO:-}${TENSOR_REV:-}" ]; then
        REV=de137ab1560477dfa3c71f2376e366f0cb2c7abe
    fi
    printf 'integration: cloning CPU tensor library into scratch\n' >&2
    if ! git clone --quiet -- "$REPO" "$SCRATCH/blood-tensor"; then
        printf 'integration: could not clone %s (set TENSOR_REPO or TENSOR_UPSTREAM)\n' "$REPO" >&2
        exit 2
    fi
    if [ -n "$REV" ]; then
        if ! git -C "$SCRATCH/blood-tensor" checkout --quiet --detach "$REV" --; then
            printf 'integration: could not check out TENSOR_REV=%s from %s\n' "$REV" "$REPO" >&2
            exit 2
        fi
    fi
    UPSTREAM="$SCRATCH/blood-tensor/tensor"
fi

if [ ! -f "$UPSTREAM/package.blood" ] || [ ! -f "$UPSTREAM/tensor.blood" ]; then
    printf 'integration: tensor package not found at %s (set TENSOR_UPSTREAM or TENSOR_REPO/TENSOR_REV)\n' "$UPSTREAM" >&2
    exit 2
fi

# Build a throwaway workspace: upstream tensor is copied only into the temp dir,
# never into this repository. tensor_metal is copied alongside it and the root
# package.lock pins the Metal dependency.
mkdir -p "$SCRATCH/tensor" "$SCRATCH/tensor_metal" "$SCRATCH/integration"
cp -R "$UPSTREAM/." "$SCRATCH/tensor/"
rm -rf -- "$SCRATCH/tensor/.blood"
cp "$ROOT/tensor_metal/package.blood" "$ROOT/tensor_metal/tensor_metal.blood" "$ROOT/tensor_metal/kernels.blood" "$ROOT/tensor_metal/tensor_metal_tests.blood" "$SCRATCH/tensor_metal/"
cp "$ROOT/integration/package.blood" "$ROOT/integration/main.blood" "$SCRATCH/integration/"
cp "$ROOT/package.lock" "$SCRATCH/package.lock"
cat > "$SCRATCH/workspace.blood" <<'EOF'
Workspace {
    members: ["integration", "tensor", "tensor_metal"]
}
EOF

cd "$SCRATCH"
"$BLOOD" pkg fetch
"$BLOOD" build integration.main --release -o "$SCRATCH/integration_smoke"
"$SCRATCH/integration_smoke"
