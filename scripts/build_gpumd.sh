#!/usr/bin/env bash
# Build the native GPUMD binary for mliport's NEP runtime.
#
# Usage:
#   ./scripts/build_gpumd.sh [--source DIR]
#   ./scripts/build_gpumd.sh --wpe DIR --wpe-lib DIR [--source DIR]
#
# Without --source, clones upstream GPUMD and checks out the tested commit.
# With --source DIR, builds the existing checkout without touching its git
# state (including uncommitted changes). Installs to <repo>/.gpumd/gpumd and
# records commit, toolkit, architecture and SHA-256 in .gpumd/gpumd.json.
#
# With --wpe and --wpe-lib, builds <repo>/.gpumd/gpumd-wpe instead, for
# NEP_RUNTIME=wpe. --wpe is a checkout of Wisevolve-Potential-Engine; --wpe-lib
# is the unpacked binary package, which holds lib/libwisevolve_potential.so and
# has to stay where it is. An existing .gpumd/gpumd is not changed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TESTED_COMMIT="f5fce15f90e79d36c1e9a23b308b4b0d8c17f597"
UPSTREAM_URL="https://github.com/brucefan1983/GPUMD.git"
# GPUMD master after 2026-11-19 cannot be built with WPE 1.0.0.
# Keep in step with WPE_GPUMD_COMMIT in mliport/mliport/gpumd/wpe.py.
WPE_TESTED_COMMIT="aa63ffdd60dc57c03b5641a9b29eb329514452c9"
SOURCE_DIR=""
WPE_DIR=""
WPE_LIB_DIR=""

usage() {
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --source)
            if [ $# -lt 2 ]; then
                echo "error: --source needs a directory" >&2
                exit 2
            fi
            SOURCE_DIR="$2"
            shift 2
            ;;
        --source=*)
            SOURCE_DIR="${1#--source=}"
            shift
            ;;
        --wpe)
            [ $# -ge 2 ] || { echo "error: --wpe needs a directory" >&2; exit 2; }
            WPE_DIR="$2"
            shift 2
            ;;
        --wpe-lib)
            [ $# -ge 2 ] || { echo "error: --wpe-lib needs a directory" >&2; exit 2; }
            WPE_LIB_DIR="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

fail() {
    echo "error: $*" >&2
    exit 1
}

program="gpumd"
if [ -n "$WPE_DIR$WPE_LIB_DIR" ]; then
    program="gpumd-wpe"
    TESTED_COMMIT="$WPE_TESTED_COMMIT"
    [ -f "$WPE_DIR/integration/gpumd/wpe_adapter.cu" ] ||
        fail "--wpe must be a checkout of Wisevolve-Potential-Engine: '$WPE_DIR'"
    [ -f "$WPE_LIB_DIR/lib/libwisevolve_potential.so" ] ||
        fail "--wpe-lib must hold lib/libwisevolve_potential.so: '$WPE_LIB_DIR'"
    WPE_DIR="$(cd "$WPE_DIR" && pwd)"
    WPE_LIB_DIR="$(cd "$WPE_LIB_DIR" && pwd)"
fi

command -v make >/dev/null 2>&1 || fail "make is required to build GPUMD"
if [ -z "$SOURCE_DIR" ] && ! command -v git >/dev/null 2>&1; then
    fail "git is required to clone GPUMD when --source is not given"
fi
if ! command -v nvcc >/dev/null 2>&1; then
    fail "nvcc (CUDA toolkit) not found on PATH. Install a CUDA toolkit (V100/sm_70 needs CUDA 12.x) and put nvcc on PATH."
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    fail "nvidia-smi not found; cannot detect the GPU architecture for CUDA_ARCH"
fi

compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')"
if ! printf '%s' "$compute_cap" | grep -Eq '^[0-9]+\.[0-9]+$'; then
    fail "could not determine GPU compute capability from nvidia-smi (got '$compute_cap')"
fi
arch="sm_${compute_cap/./}"

# Parse the CUDA toolkit major version from nvcc --version.
nvcc_output="$(nvcc --version 2>&1 || true)"
toolkit_major="$(printf '%s\n' "$nvcc_output" | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n 1)"
toolkit_version="$(printf '%s\n' "$nvcc_output" | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
if [ -z "$toolkit_major" ]; then
    # Some CUDA builds print "Cuda compilation tools, release 12.9, V12.9.86".
    toolkit_version="$(printf '%s\n' "$nvcc_output" | sed -n 's/.*V\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
    toolkit_major="${toolkit_version%%.*}"
fi
if [ -z "$toolkit_major" ]; then
    fail "could not determine the CUDA toolkit version from 'nvcc --version'"
fi
if [ "$toolkit_major" -ge 13 ] 2>/dev/null; then
    case "$arch" in
        sm_50|sm_52|sm_60|sm_61|sm_70)
            fail "CUDA 13+ dropped compilation for Maxwell, Pascal and Volta ($arch); a V100 needs a CUDA 12.x toolkit (nvcc 12.x)."
            ;;
    esac
fi

nvidia_root=""
nvcc_path="$(command -v nvcc)"
if command -v readlink >/dev/null 2>&1; then
    nvcc_real="$(readlink -f "$nvcc_path" 2>/dev/null || printf '%s' "$nvcc_path")"
    candidate_root="$(dirname "$(dirname "$nvcc_real")")"
    if [ -d "$candidate_root/lib64" ]; then
        nvidia_root="$candidate_root"
    fi
fi

cleanup_dir=""
cleanup() {
    if [ -n "$cleanup_dir" ] && [ -d "$cleanup_dir" ]; then
        rm -rf "$cleanup_dir"
    fi
}
trap cleanup EXIT

if [ -n "$SOURCE_DIR" ]; then
    [ -d "$SOURCE_DIR" ] || fail "--source directory does not exist: $SOURCE_DIR"
    src_root="$(cd "$SOURCE_DIR" && pwd)"
    [ -d "$src_root/src" ] || fail "--source must point at a GPUMD checkout (missing src/): $src_root"
    commit="$(git -C "$src_root" rev-parse HEAD 2>/dev/null || echo unknown)"
else
    cleanup_dir="$(mktemp -d)"
    git clone "$UPSTREAM_URL" "$cleanup_dir/GPUMD"
    git -C "$cleanup_dir/GPUMD" checkout --detach "$TESTED_COMMIT"
    src_root="$cleanup_dir/GPUMD"
    commit="$TESTED_COMMIT"
fi

make_arguments=()
if [ "$program" = "gpumd-wpe" ]; then
    header="lib/wpe/wisevolve_potential_api.h"
    # makefile_wpe asks for identical copies of the header. The adapter of WPE
    # 1.0.0 also uses Potential::N1, which GPUMD removed in December 2026.
    if ! cmp -s "$src_root/src/$header" "$WPE_DIR/include/wisevolve_potential_api.h" ||
        { grep -qw N1 "$WPE_DIR/integration/gpumd/wpe_adapter.cuh" &&
            ! grep -qw N1 "$src_root/src/force/potential.cuh"; }; then
        fail "GPUMD $commit does not match the WPE release in $WPE_DIR. WPE 1.0.0 needs a GPUMD from 2026-10-14 to 2026-11-19; leave out --source to use the tested commit $WPE_TESTED_COMMIT."
    fi
    make_arguments=(-f makefile_wpe "WPE_ROOT=$WPE_DIR" "WPE_SO_ROOT=$WPE_LIB_DIR")
fi

make -C "$src_root/src" ${make_arguments[@]+"${make_arguments[@]}"} clean
# Record the toolkit's library directory in the binary: a run started from the
# TUI, the queue or another shell then finds libcublas without LD_LIBRARY_PATH.
link_flags=""
if [ -n "$nvidia_root" ]; then
    link_flags="-Xlinker -rpath -Xlinker $nvidia_root/lib64"
fi
jobs="$( (command -v nproc >/dev/null 2>&1 && nproc) || echo 4 )"
make -C "$src_root/src" ${make_arguments[@]+"${make_arguments[@]}"} "$program" CUDA_ARCH="-arch=$arch" LDFLAGS="$link_flags" -j"$jobs"

built_binary="$src_root/src/$program"
[ -f "$built_binary" ] || fail "build finished without producing $built_binary"
[ -x "$built_binary" ] || fail "$built_binary is not executable"

if command -v ldd >/dev/null 2>&1; then
    ldd_output="$(ldd "$built_binary" 2>&1 || true)"
    missing="$(printf '%s\n' "$ldd_output" | awk '/not found/ {print $1}' | sort -u)"
    if [ -n "$missing" ]; then
        lib_hint="${nvidia_root:+$nvidia_root/lib64}"
        if [ -n "$lib_hint" ]; then
            fail "built $program has missing shared libraries: $(printf '%s' "$missing" | tr '\n' ' '). Add the CUDA toolkit library directory to LD_LIBRARY_PATH: $lib_hint"
        else
            fail "built $program has missing shared libraries: $(printf '%s' "$missing" | tr '\n' ' '). Add the CUDA toolkit lib64 directory to LD_LIBRARY_PATH."
        fi
    fi
fi

install_dir="$REPO_ROOT/.gpumd"
mkdir -p "$install_dir"
cp "$built_binary" "$install_dir/$program"
chmod +x "$install_dir/$program"

if command -v sha256sum >/dev/null 2>&1; then
    sha256="$(sha256sum "$install_dir/$program" | awk '{print $1}')"
else
    sha256="$(shasum -a 256 "$install_dir/$program" | awk '{print $1}')"
fi

cat > "$install_dir/$program.json" <<JSON
{
  "commit": "$commit",
  "toolkit": "$toolkit_version",
  "architecture": "$arch",
  "sha256": "$sha256"
}
JSON

echo "[build_gpumd] installed $install_dir/$program (commit $commit, $arch, CUDA $toolkit_version)"
