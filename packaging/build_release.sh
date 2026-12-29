#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
BUILD_DIR="$ROOT/build/mingw-release"
DIST_DIR="$ROOT/dist"
STAGE_DIR="$DIST_DIR/stage"

echo "[1/5] Configuring and building MinGW-w64 release..."
cmake --preset mingw-release -S "$ROOT"
VERSION="$(sed -n 's/^CMAKE_PROJECT_VERSION:STATIC=//p' "$BUILD_DIR/CMakeCache.txt")"
test -n "$VERSION"
ZIP_PATH="$DIST_DIR/DawnwalkerEnginePatches-v${1:-$VERSION}.zip"
cmake --build --preset mingw-release

ASI="$BUILD_DIR/EnginePatches.asi"
test -f "$ASI"

echo "[2/5] Checking DLL imports (must be system DLLs only)..."
IMPORTS="$(x86_64-w64-mingw32-objdump -p "$ASI" | awk '/DLL Name:/{print $3}' | sort -u)"
echo "$IMPORTS"
for dll in $IMPORTS; do
  case "$dll" in
    KERNEL32.dll|msvcrt.dll|USER32.dll) ;;
    *) echo "ERROR: unexpected non-system DLL import: $dll" >&2; exit 1 ;;
  esac
done

echo "[3/5] Running offline unit & differential tests..."
WINE_BIN="${WINE_BIN:-wine}"
if command -v "$WINE_BIN" >/dev/null 2>&1; then
  WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/unit_tests.exe"
  if [[ -f "${GOG_EXE:-}" ]]; then
    WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/mapped_image_test.exe" "Z:${GOG_EXE//\//\\}"
  fi
  if [[ -f "${STEAM_EXE:-}" ]]; then
    WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/mapped_image_test.exe" "Z:${STEAM_EXE//\//\\}"
  fi
else
  echo "WARN: Wine not found at $WINE_BIN; skipping offline test execution"
fi

echo "[4/5] Staging NexusMods release archive..."
rm -rf "$STAGE_DIR" "$ZIP_PATH"
PLUGIN_DIR="$STAGE_DIR/Binaries/Win64/plugins"
mkdir -p "$PLUGIN_DIR"
cp "$ASI" "$ROOT/packaging/EnginePatches.ini" "$PLUGIN_DIR/"
x86_64-w64-mingw32-strip --strip-unneeded "$PLUGIN_DIR/EnginePatches.asi"

echo "[5/5] Creating zip archive..."
(cd "$STAGE_DIR" && zip -9 "$ZIP_PATH" Binaries/Win64/plugins/EnginePatches.{asi,ini})
rm -rf "$STAGE_DIR"

ls -lh "$ZIP_PATH"
sha256sum "$ZIP_PATH"
