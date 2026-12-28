#!/bin/env bash
#
# Build target/initrd-<name>.img for every directory in initrd/. Skips "busybox"
# if there is no statically linked busybox in PATH, unless BUSYBOX names one, see
# initrd/build.sh.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INITRD_DIR="$SCRIPT_DIR/../initrd"

for dir in "$INITRD_DIR"/*/; do
  [ -d "$dir" ] || continue
  name="$(basename -- "$dir")"

  status=0
  "$INITRD_DIR/build.sh" "$name" || status=$?

  # Without a usable busybox in PATH, build the others only
  if [ "$status" -eq 2 ] && [ -z "${BUSYBOX:-}" ]; then
    echo "Skipped $name"
  elif [ "$status" -ne 0 ]; then
    exit "$status"
  fi
done
