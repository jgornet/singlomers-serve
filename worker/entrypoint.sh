#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/numba-cache
cp -a /opt/numba-cache/. /tmp/numba-cache/
export NUMBA_CACHE_DIR=/tmp/numba-cache
exec singlomers-worker "$@"
