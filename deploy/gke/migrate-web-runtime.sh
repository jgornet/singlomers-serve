#!/usr/bin/env bash
# Live pre-seed, offline backfill, and cutover delta sync script (designs/web-runtime.org, C24).
set -euo pipefail

MODE="${1:?usage: migrate-web-runtime.sh preseed|delta}"
DATA_DIR="${DATA_DIR:-/data}"
MARKER="${MARKER_FILE:-/var/run/migrate/last_preseed.epoch}"
WASABI_ENDPOINT="${WASABI_ENDPOINT:-https://s3.wasabisys.com}"
WASABI_BUCKET="${WASABI_BUCKET:?WASABI_BUCKET required}"
GCS_BUCKET="${GCS_BUCKET:?GCS_BUCKET required}"

mkdir -p "$(dirname "$MARKER")"

sync_objects() {
  for sub in samples runs batches; do
    if [[ -d "${DATA_DIR}/${sub}" ]]; then
      aws s3 sync "${DATA_DIR}/${sub}" "s3://${WASABI_BUCKET}/${sub}" --endpoint-url "$WASABI_ENDPOINT"
    fi
  done
}

case "$MODE" in
  preseed)
    date +%s >"$MARKER"
    sync_objects
    singlomers-worker backfill --offline --db "${DATA_DIR}/web.db" --data-dir "$DATA_DIR" --gcs "$GCS_BUCKET"
    ;;
  delta)
    SINCE="$(cat "$MARKER")"
    sync_objects
    singlomers-worker backfill --offline --db "${DATA_DIR}/web.db" --data-dir "$DATA_DIR" --gcs "$GCS_BUCKET" --changed-since "$SINCE"
    singlomers-web migrate-sqlite --web-db "${DATA_DIR}/web.db" --oauth-db "${DATA_DIR}/oauth.db" --verify-manifests
    ;;
  *)
    echo "unknown mode: $MODE (want preseed or delta)" >&2
    exit 1
    ;;
esac
