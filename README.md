# Dawnwalker Engine Patches (v0.1.0 Experimental)

**Lossless C++23 engine & runtime DXIL shader performance patches for *The Blood of Dawnwalker* (Unreal Engine 5.5.4, build 1.2.1 / CL 276474).**

`EnginePatches.asi` fixes real CPU, GPU, shader, streaming, and frame-pacing bottlenecks directly inside Unreal Engine 5.5.4 at runtime without lowering graphics settings, modifying game files on disk, redistributing shader binaries, or introducing visual compromises.

## Measured Results (3440x1440, Default Game Settings)

Measured on the deterministic `village1` moving route (GOG 1.2.1, RTX 3080 Ti, 8-core CPU, Linux Wine/Proton, zero instrumentation attached, quiet host `0.55-0.59` bg cores, 2 runs per launch averaged, `0.000` route angle error):

| Configuration | Active Patches | Avg FPS | Mean (ms) | p50 (ms) | p95 (ms) | p99 (ms) | 1% Low (FPS) | >=16.7 ms | >=20 ms | >=25 ms | >=33.3 ms | Max (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock (no ASI)** | 0 | 62.63 | 15.968 | 15.505 | 20.781 | 24.435 | 37.62 | 2,048 | 425 | 50.5 | 1.5 | 38.08 |
| **EnginePatches (Default INI)** | 38 | **78.18** (+24.8%) | **12.791** (-3.18 ms) | **12.538** | **15.598** | **18.333** (-6.10 ms) | **49.56** (+31.7%) | **197.5** (-90.4%) | **29.5** (-93.1%) | **2.0** (-96.0%) | **0** (-100%) | **28.84** |
| **EnginePatches (+ Optional D3D12)** | 40 | **80.34** (+28.3%) | **12.447** (-3.52 ms) | **12.155** | **15.340** | **18.221** (-6.21 ms) | **49.49** (+31.6%) | **179.0** (-91.3%) | **31.5** (-92.6%) | **3.5** (-93.1%) | **0** (-100%) | **27.98** |

- **Visual equivalence (standing `ManualSave0`, 3440x1440):** identical to stock within temporal TAA / shadow-jitter same-state spread (`mean=6.20, p50=1.0`, matching baseline variation `6.09`).
- **Zero-regression parity vs. legacy C reference:** `80.34` vs `80.43` FPS (`+0.014 ms` mean, well inside run-to-run spread `0.080 ms`), `0` frames >= 33.3 ms (vs `1`), and lower max frame time (`27.98` vs `31.96 ms`).

## Quick Install (3 Steps)

1. Install [Ultimate ASI Loader (x64)](https://github.com/ThirteenAG/Ultimate-ASI-Loader/releases) (`dinput8.dll` or `dwmapi.dll`) into `<GameFolder>\Dawnwalker\Binaries\Win64\` (skip if you already use UE4SS or another ASI loader).
2. Extract the release zip into `<GameFolder>` so the plugin sits at:
   - `<GameFolder>\Dawnwalker\Binaries\Win64\plugins\EnginePatches.asi`
   - `<GameFolder>\Dawnwalker\Binaries\Win64\plugins\EnginePatches.ini`
3. Launch the game normally and verify `%LOCALAPPDATA%\Dawnwalker\Saved\Logs\EnginePatches.log`.

## Key Features & Safety

- **44 verified patches across 12 subsystems:** D3D12 RHI, Nanite, Lumen, Global Distance Fields, Virtual Texturing, IOStore Streaming, Chaos Physics, Chaos Cloth, Skeletal Animation, Scene/RVT, Garbage Collection, Scheduling, Platform/Wine, and **in-memory SM 6.6 DXIL compute shader optimization** (`ShaderSceneCullingBounds`, `ShaderLumenPow2Div`, `ShaderNaniteWPOLoopLDS`). See [docs/patches.md](docs/patches.md).
- **Zero external shader packs:** GPU compute shader passes transform UE's own SM 6.6 DXIL bytecode in memory at `RHICreateComputeShader` with full retail DXBC container hash signing, working cross-platform (Windows + Linux/Proton) and cross-vendor (NVIDIA/AMD/Intel) with a single ASI file.
- **Dual storefront support:** Verified offline on both **GOG 1.2.1** (`ts=0x8d3eb168`) and **Steam 1.2.1** (`ts=0x6c93de8e`) with 44/44 atomic install and exact `.text`/`.rdata` rollback.
- **Strictly atomic & fail-closed:** Every code patch uses single-shot aligned 8-byte (`InterlockedCompareExchange64`) or 16-byte (`LOCK CMPXCHG16B`) CAS against expected original bytes. Zero non-atomic `memcpy` code writes, strict W^X page-isolated `PAGE_EXECUTE_READ` trampolines, and module pinning (`GET_MODULE_HANDLE_EX_FLAG_PIN`).
- **Code-enforced hardware/OS gating:** CPU instruction sets (`AVX`, `FMA`, `ERMS`, `CMPXCHG16B` with OSXSAVE/XCR0 checks), OS (`WineOnly` for `FastMemcpyERMS`), GPU vendor (`NvidiaVerified` for `NanitePersistentCull`), and RAM headroom (`IoScatterBlockCache` auto-sizes `128-512 MiB`) are enforced automatically in code.
- **Zero external dependencies:** Imports only `KERNEL32.dll`, `msvcrt.dll`, and `USER32.dll`.

## Building from Source

### Cross-compiling on Linux (MinGW-w64 GCC 14+)

```bash
cmake --preset mingw-release
cmake --build --preset mingw-release
./packaging/build_release.sh 0.1.0
```

### Native Windows (MSVC 2022+ / CMake 3.25+)

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

## Documentation

- [Complete Patch Reference (44 Patches)](docs/patches.md)

## License

MIT License. See [LICENSE](LICENSE).
