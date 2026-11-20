#!/bin/env bash
#
# Build target/initrd-<name>.img for every directory in initrd/.

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INITRD_DIR="$SCRIPT_DIR/../initrd"

for dir in "$INITRD_DIR"/*/; do
  [ -d "$dir" ] || continue
  "$INITRD_DIR/build.sh" "$(basename -- "$dir")"
done
