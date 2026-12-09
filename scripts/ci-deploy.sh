#!/usr/bin/env bash
# The deploy job of .github/workflows/web.yml (designs/web-app.org, Deploy).
# It sets image.tag in deploy/cluster/singlomers-web.yaml to the commit whose
# image the job pushed, and pushes that change to main. Argo CD then deploys it.
# When the file already names a later commit, it does nothing, so a slow run of
# an earlier push never rolls back a later one. A rejected push, by a deploy of
# another run, is retried on the new main.
#
# Usage: scripts/ci-deploy.sh <commit>   (in a clone with full history)
set -euo pipefail
sha="$1"
values=deploy/cluster/singlomers-web.yaml
# The deploy commit takes the title of the commit it deploys.
title="$(git log -1 --format=%s "$sha")"

# The tag of the image block, the only "tag:" key at two spaces under it.
current_tag() {
  awk '/^image:/ {i=1; next} /^[^ #]/ {i=0} i && /^  tag:/ {gsub(/[" ]/, "", $2); print $2; exit}' "$values"
}

set_tag() {
  awk -v sha="$sha" '/^image:/ {i=1; print; next} /^[^ #]/ {i=0}
    i && /^  tag:/ {print "  tag: \"" sha "\""; next} {print}' "$values" > "$values.new"
  mv "$values.new" "$values"
}

for attempt in 1 2 3 4 5; do
  git fetch -q origin main
  git checkout -q -B main origin/main
  current="$(current_tag)"
  if [ "$current" = "$sha" ]; then
    echo "$values already names $sha"
    exit 0
  fi
  if [ -n "$current" ] && git merge-base --is-ancestor "$sha" "$current" 2>/dev/null; then
    echo "$values names $current, which is later than $sha: nothing to do"
    exit 0
  fi
  set_tag
  [ "$(current_tag)" = "$sha" ] || { echo "could not set image.tag in $values" >&2; exit 1; }
  git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
    commit -q -m "deploy: $title" -m "image.tag is $sha (designs/web-app.org)." -- "$values"
  if git push -q origin main; then
    echo "deployed $sha: $(git rev-parse --short HEAD) on main"
    exit 0
  fi
  echo "push rejected, attempt $attempt: main moved, retrying" >&2
  sleep $((attempt * 2))
done
echo "could not push the tag commit" >&2
exit 1
