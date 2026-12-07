#!/bin/bash
# Copy this machine's generated data (outputs/, which git ignores) to Google Drive with rclone.
#
# Usage, from anywhere: scripts/push_outputs.sh <source outputs dir> <name on the remote>
#   Mac:    scripts/push_outputs.sh ~/neuro-proj/outputs mac
#   Adroit: scripts/push_outputs.sh /scratch/network/$USER/neuro-proj/outputs adroit-main
#           scripts/push_outputs.sh /scratch/network/$USER/neuro-proj-speedprior/outputs adroit-speedprior
#
# The files go to $NEUROSIM_DATA_REMOTE/<name>/ (default remote: neurosim-drive:neurosim-data,
# a private folder of the Drive that `rclone config` authorised; docs/NEXT-STEPS.md, "Data").
# `rclone copy` only adds and updates: a file deleted here stays on Drive, and nothing on Drive
# is ever deleted by this script. Files already there with the same size and checksum are
# skipped, so running it again after new results sends only what changed. Afterwards
# `rclone check` compares every file's checksum, and MANIFEST.txt records where, when and
# from which commit the copy was made.
set -euo pipefail
source="${1:?source outputs directory}"
name="${2:?name of this copy on the remote}"
remote="${NEUROSIM_DATA_REMOTE:-neurosim-drive:neurosim-data}/$name"
repo="$(cd "$(dirname "$0")/.." && pwd)"
manifest="$(mktemp)"
{
  echo "copy of:   $(hostname):$(cd "$source" && pwd)"
  echo "made:      $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "repo:      $(git -C "$repo" rev-parse HEAD) ($(git -C "$repo" rev-parse --abbrev-ref HEAD))"
  echo "sizes:"
  du -sh "$source"/* | sed 's/^/  /'
} > "$manifest"
rclone copy "$source" "$remote" --transfers 4 --checkers 8 --drive-chunk-size 64M \
  --stats 60s --stats-one-line
rclone check "$source" "$remote" --one-way
rclone copyto "$manifest" "$remote/MANIFEST.txt"
rm -f "$manifest"
echo "copied $source to $remote"
