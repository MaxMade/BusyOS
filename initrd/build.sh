#!/bin/env bash
#
# Pack initrd/<name> into target/initrd-<name>.img as a cpio archive (newc format).
#
# Usage: initrd/build.sh [name]    (default: test)

set -Eeuo pipefail

INITRD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:-test}"
SRC="$INITRD_DIR/$NAME"
OUT="$INITRD_DIR/../target/initrd-$NAME.img"

if [ ! -d "$SRC" ]; then
  echo "error: no such initrd tree: $SRC" >&2
  exit 1
fi

(cd -- "$SRC" && find . -mindepth 1 | LC_ALL=C sort | cpio --quiet -o -H newc --owner=0:0 --reproducible) > "$OUT"
echo "Wrote $OUT ($(stat -c %s -- "$OUT") bytes)"
