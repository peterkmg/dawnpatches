#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BUILD_DIR="$ROOT/build/mingw-release"
DIST_DIR="$ROOT/dist"
STAGE_DIR="$BUILD_DIR/stage"
PLUGIN_DIR="$STAGE_DIR/Binaries/Win64/plugins"

# The local installer consumes this directory only after a successful build.
rm -rf "$STAGE_DIR"
trap 'rm -rf "$STAGE_DIR"' EXIT
echo "[1/4] Building MinGW-w64 GCC release..."
cmake --preset mingw-release
cmake --build --preset mingw-release
VERSION="$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$BUILD_DIR/CMakeCache.txt" | tr -d '\r')"
test -n "$VERSION"
ZIP_PATH="$DIST_DIR/DawnwalkerEnginePatches-v${1:-$VERSION}.zip"

echo "[2/4] Staging plugin and checking DLL imports..."
mkdir -p "$PLUGIN_DIR" "$DIST_DIR"
cp packaging/EnginePatches.ini "$PLUGIN_DIR/"
ASI="$PLUGIN_DIR/EnginePatches.asi"
# GNU strip otherwise replaces the linker's zero PE timestamp.
SOURCE_DATE_EPOCH=0 x86_64-w64-mingw32-strip --strip-unneeded -o "$ASI" "$BUILD_DIR/EnginePatches.asi"
sha256sum "$ASI"
IMPORTS="$(x86_64-w64-mingw32-objdump -p "$ASI" | tr -d '\r' | awk '/DLL Name:/{print $3}' | sort -u)"
test -n "$IMPORTS"
echo "$IMPORTS"
for dll in $IMPORTS; do
  case "$dll" in
    KERNEL32.dll|USER32.dll|msvcrt.dll) ;;
    *) echo "ERROR: unexpected non-system DLL import: $dll" >&2; exit 1 ;;
  esac
done

echo "[3/4] Running offline tests..."
WINE_BIN="${WINE_BIN:-wine}"
if command -v "$WINE_BIN" >/dev/null 2>&1; then
  export WINEDEBUG=-all
  "$WINE_BIN" "$BUILD_DIR/unit_tests.exe" "Z:${ASI//\//\\}"
  for exe in "${GOG_EXE:-}" "${STEAM_EXE:-}"; do
    if [[ -f "$exe" ]]; then
      "$WINE_BIN" "$BUILD_DIR/mapped_image_test.exe" "Z:${exe//\//\\}"
    fi
  done
else
  echo "WARN: Wine not found at $WINE_BIN; skipping offline test execution"
fi

echo "[4/4] Creating zip archive..."
rm -f "$ZIP_PATH"
(cd "$STAGE_DIR" && cmake -E tar cf "$ZIP_PATH" --format=zip -- Binaries/Win64/plugins/EnginePatches.{asi,ini})
ls -lh "$ZIP_PATH"
sha256sum "$ZIP_PATH"
trap - EXIT
