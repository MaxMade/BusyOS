#!/bin/env bash
#
# Pack initrd/<name> into target/initrd-<name>.img as a cpio archive (newc format).
#
# Usage: initrd/build.sh [name]    (default: test)
#
# The tree "busybox" needs a statically linked busybox, which is not part of the
# repository. It is taken from PATH, or from BUSYBOX if that is set:
#
#   BUSYBOX=/path/to/busybox initrd/build.sh busybox
#
# Exits with 2 if there is no such busybox.

set -Eeuo pipefail

INITRD_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NAME="${1:-test}"
SRC="$INITRD_DIR/$NAME"
OUT="$INITRD_DIR/../target/initrd-$NAME.img"
BUSYBOX="${BUSYBOX:-$(type -P busybox || true)}"

die() {
  echo "error: $1" >&2
  exit "${2:-1}"
}

[ -d "$SRC" ] || die "no such initrd tree: $SRC"

# Add what git does not store to a copy of the tree: the binary, and empty
# directories
if [ "$NAME" = "busybox" ]; then
  [ -n "$BUSYBOX" ] || die "no busybox in PATH, set BUSYBOX to a statically linked one" 2
  [ -f "$BUSYBOX" ] || die "no such file: $BUSYBOX" 2

  # A dynamically linked one would need its loader and libraries, too
  HEADERS="$(LC_ALL=C readelf -lW -- "$BUSYBOX")" || die "not an ELF file: $BUSYBOX" 2
  if grep -q INTERP <<< "$HEADERS"; then
    die "dynamically linked: $BUSYBOX, set BUSYBOX to a statically linked one" 2
  fi

  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf -- "$TMP_DIR"' EXIT

  cp -a -- "$SRC/." "$TMP_DIR"
  mkdir -p -- "$TMP_DIR"/{dev,proc,sys,tmp}
  chmod 1777 -- "$TMP_DIR/tmp"
  install -D -m 755 -- "$BUSYBOX" "$TMP_DIR/sbin/busybox"
  SRC="$TMP_DIR"
fi

(cd -- "$SRC" && find . -mindepth 1 | LC_ALL=C sort | cpio --quiet -o -H newc --owner=0:0 --reproducible) > "$OUT"
echo "Wrote $OUT ($(stat -c %s -- "$OUT") bytes)"
