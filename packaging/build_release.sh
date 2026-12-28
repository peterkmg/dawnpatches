#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${1:-1.0.0}"
BUILD_DIR="$ROOT/build/mingw-release"
DIST_DIR="$ROOT/dist"
STAGE_DIR="$DIST_DIR/stage"
ZIP_PATH="$DIST_DIR/DawnwalkerEnginePatches-v${VERSION}.zip"

echo "[1/5] Configuring and building MinGW-w64 release..."
cmake --preset mingw-release -S "$ROOT"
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
WINE_BIN="${WINE_BIN:-/usr/share/steam/compatibilitytools.d/proton-ge-custom-portage/files/bin/wine}"
if command -v "$WINE_BIN" >/dev/null 2>&1; then
  WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/unit_tests.exe"
  GOG_EXE="/media/uno/games-win/Dawnwalker/Dawnwalker/Binaries/Win64/Dawnwalker.exe"
  STEAM_EXE="/media/data/torrent/The.Blood.of.Dawnwalker-InsaneRamZes/_original files/Dawnwalker/Binaries/Win64/Dawnwalker.exe"
  if [[ -f "$GOG_EXE" ]]; then
    WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/mapped_image_test.exe" "Z:${GOG_EXE//\//\\}"
  fi
  if [[ -f "$STEAM_EXE" ]]; then
    WINEDEBUG=-all "$WINE_BIN" "$BUILD_DIR/mapped_image_test.exe" "Z:${STEAM_EXE//\//\\}"
  fi
else
  echo "WARN: Wine not found at $WINE_BIN; skipping offline test execution"
fi

echo "[4/5] Staging NexusMods release archive..."
rm -rf "$STAGE_DIR" "$ZIP_PATH"
mkdir -p "$STAGE_DIR/Dawnwalker/Binaries/Win64/plugins"
cp "$ASI" "$STAGE_DIR/Dawnwalker/Binaries/Win64/plugins/EnginePatches.asi"
x86_64-w64-mingw32-strip --strip-unneeded "$STAGE_DIR/Dawnwalker/Binaries/Win64/plugins/EnginePatches.asi"
cp "$ROOT/packaging/EnginePatches.ini" "$STAGE_DIR/Dawnwalker/Binaries/Win64/plugins/EnginePatches.ini"
cp "$ROOT/LICENSE" "$STAGE_DIR/LICENSE.txt"

cat > "$STAGE_DIR/README.txt" <<'EOF'
Dawnwalker Engine Patches
=========================

Lossless C++23 engine performance patches for The Blood of Dawnwalker
(UE 5.5.4, GOG 1.2.1 & Steam 1.2.1, CL 276474).

Installation (3 steps):
1. Install Ultimate ASI Loader (win64 dinput8.dll or dwmapi.dll) into:
     <GameFolder>\Dawnwalker\Binaries\Win64\
   (If you already use UE4SS or another ASI loader, skip step 1.)
2. Extract the "Dawnwalker" folder from this archive into your game root so you have:
     <GameFolder>\Dawnwalker\Binaries\Win64\plugins\EnginePatches.asi
     <GameFolder>\Dawnwalker\Binaries\Win64\plugins\EnginePatches.ini
3. Launch the game normally.

Verification:
  Check %LOCALAPPDATA%\Dawnwalker\Saved\Logs\EnginePatches.log after launching.
  Every enabled patch logs its status; any unsupported build fails closed cleanly.

Uninstall:
  Delete EnginePatches.asi and EnginePatches.ini from plugins\. No game files are modified.
EOF

echo "[5/5] Creating zip archive..."
mkdir -p "$DIST_DIR"
(cd "$STAGE_DIR" && zip -r -9 "$ZIP_PATH" .)
rm -rf "$STAGE_DIR"

ls -lh "$ZIP_PATH"
sha256sum "$ZIP_PATH"
