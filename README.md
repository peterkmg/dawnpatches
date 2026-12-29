# Dawnwalker Engine Patches

An x64 ASI plugin for *The Blood of Dawnwalker* **1.2.1 (CL 276474)** on GOG and Steam.
It targets frame-time spikes during streaming, rendering and crowded scenes. It patches
Unreal Engine and compute shaders in memory, leaving game files and graphics settings alone.

## Install

1. Open the game's `Dawnwalker\Binaries\Win64` folder, where `Dawnwalker.exe` lives.
   If you don't already have a loader for `plugins\*.asi`, take the x64 `dinput8.dll` from
   [Ultimate ASI Loader](https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases),
   rename it to `version.dll` (or `winmm.dll` if another mod already uses `version.dll`),
   and put it here.
2. Extract the release ZIP into the **`Dawnwalker` folder that contains `Binaries`**.
   Check that `EnginePatches.asi` and `EnginePatches.ini` are together in
   `Binaries\Win64\plugins\`.
3. Launch the game and check `%LOCALAPPDATA%\Dawnwalker\Saved\Logs\EnginePatches.log`
   for the game build and active patches. Unrecognized builds stay unpatched.

**On Wine or Proton**, set the loader DLL override to native, then builtin. For `version.dll`,
use `WINEDLLOVERRIDES="version=n,b" %command%` in Steam launch options.

Edit `EnginePatches.ini` to turn [individual patches](docs/patches.md) on or off.

## Build

On Linux with CMake 3.25+, Ninja and x64 MinGW-w64 GCC 14+, run
`./packaging/build_release.sh` to create the ZIP in `dist/`.

[MIT license](LICENSE)
