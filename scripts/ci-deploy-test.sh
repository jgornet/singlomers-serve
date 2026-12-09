#!/usr/bin/env bash
# Test scripts/ci-deploy.sh in a temporary repository (T15).
set -euo pipefail

script="$(cd "$(dirname "$0")" && pwd)/ci-deploy.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

git init -q --bare "$tmp/origin.git"
git clone -q "$tmp/origin.git" "$tmp/work"
cd "$tmp/work"
git config user.name test
git config user.email test@example.com
git checkout -q -b main

mkdir -p deploy/cluster
cat > deploy/cluster/singlomers-web.yaml <<'EOF'
image:
  repository: cr.jamesgornet.com/singlomers/singlomers-web
  pullPolicy: IfNotPresent
  tag: "0.1.0"
EOF
git add deploy/cluster/singlomers-web.yaml
git commit -q -m "initial values"
sha1="$(git rev-parse HEAD)"

echo "change 2" > note.txt
git add note.txt
git commit -q -m "add feature two"
sha2="$(git rev-parse HEAD)"
git push -q -u origin main

# 1. Deploying sha2 sets image.tag to sha2 and pushes a deploy commit.
"$script" "$sha2" >/dev/null
grep -q "tag: \"$sha2\"" deploy/cluster/singlomers-web.yaml
head_after_sha2="$(git rev-parse HEAD)"
[ "$(git log -1 --format=%s)" = "deploy: add feature two" ]

# 2. Deploying older sha1 does nothing (no rollback commit).
"$script" "$sha1" >/dev/null
grep -q "tag: \"$sha2\"" deploy/cluster/singlomers-web.yaml
[ "$(git rev-parse HEAD)" = "$head_after_sha2" ]

echo "ok"
