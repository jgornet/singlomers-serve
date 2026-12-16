#!/usr/bin/env bash
# Run the server as a Cedana job on this machine, send the golden tissue, dump, restore, send it again and
# compare the outputs byte for byte. Needs a running Cedana daemon with the GPU plugin.
#
#   scripts/check-restore.sh <model dir> <work dir> [extra server arguments, e.g. --deterministic]
#
# Environment: CEDANA (the cedana command, default "cedana"), PORT (default 8767), JID (default sserve-check),
# PYTHON (a Python with singlomers-serve installed, default "python3").
set -euo pipefail
model=$(realpath "$1"); work=$(realpath -m "$2"); shift 2
cedana=${CEDANA:-cedana}; port=${PORT:-8767}; jid=${JID:-sserve-check}; python=${PYTHON:-python3}
here=$(dirname "$(realpath "$0")")
mkdir -p "$work"; rm -rf "$work/dump"; mkdir -p "$work/dump"
now() { date +%s.%N; }
since() { echo "$(now) - $1" | bc; }
wait_ready() { for _ in $(seq 1 600); do curl -sf "127.0.0.1:$port/v1/models" >/dev/null && return 0; sleep 0.2; done; return 1; }
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader; }
cleanup() { $cedana kill "$jid" >/dev/null 2>&1 || true; }
trap cleanup EXIT

start=$(now)
$cedana run process -g --jid "$jid" -o "$work/server.log" -- \
    "$(dirname "$python")/singlomers-serve" --model "$model" --port "$port" --tasks embedding,simulation "$@" >/dev/null
wait_ready || { tail -20 "$work/server.log"; exit 1; }
echo "{\"event\": \"cold_start\", \"seconds\": $(since "$start"), \"gpu\": \"$(gpu)\"}"
"$python" "$here/golden_request.py" "$port" "$model/config.json" "$work/before"
echo "{\"event\": \"after_traffic\", \"gpu\": \"$(gpu)\"}"

start=$(now)
$cedana dump job "$jid" --dir "$work/dump" --compression none >/dev/null
echo "{\"event\": \"dump\", \"seconds\": $(since "$start"), \"size\": \"$(du -sh "$work/dump" | cut -f1)\"}"

start=$(now)
$cedana restore job "$jid" >/dev/null
wait_ready || { tail -20 "$work/server.log"; exit 1; }
echo "{\"event\": \"restore\", \"seconds\": $(since "$start"), \"gpu\": \"$(gpu)\"}"
"$python" "$here/golden_request.py" "$port" "$model/config.json" "$work/after"

status=0
for task in embedding simulation; do
    if cmp -s "$work/before.$task" "$work/after.$task"; then match=true; else match=false; status=1; fi
    echo "{\"event\": \"compare\", \"task\": \"$task\", \"identical\": $match}"
done
exit $status
