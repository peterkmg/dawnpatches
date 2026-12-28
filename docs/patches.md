# Patch Reference (44 Patches)

All 44 patches are grouped into three player-facing INI sections (`[General]`, `[Optional]`, `[Platform]`) plus `[Diagnostics]`. Compatibility requirements (OS, CPU instruction sets, GPU vendor) are enforced in code regardless of INI settings.

## `[General]` (39 Lossless Universal Patches, Default: `auto` = ON)

| Patch | Subsystem | Requirement | What It Does |
| --- | --- | --- | --- |
| `AllocInfoKeyFix` | D3D12 | Any | Fixes UE 5.5 D3D12 resource-allocation cache key bug to prevent repeated false cache misses. |
| `ComputePsoCacheFast` | D3D12 | Any | Lock-free seqlock fast path for hot compute PSO cache lookups without reader contention. |
| `ScatterUploadKeepCap` | D3D12 | Any | Retains scatter-upload staging `TArray` capacity across frames to eliminate repeated reallocs. |
| `D3D12SRVResidencyDedup` | D3D12 | Any | Deduplicates redundant SRV residency handle registrations inside D3D12 command recording. |
| `PSOFirstUseGuard` | D3D12 | `CMPXCHG16B` | Checks `[stats+0] == -1` before executing `lock cmpxchg` on already-stamped PSOs. |
| `NaniteCurrentHZBCull` | Nanite | Any | Builds current-frame Nanite-only FurthestHZB before non-Nanite deferred culling (zero 1-frame camera-turn lag). |
| `NaniteVisibleBins` | Nanite | Any | Topology-cached inverted Bin -> Primitive visibility culling for main-view and VSM Nanite bins. |
| `NaniteRasterBatch` | Nanite | Any | Deduplicates per-bin PSO/pass/view state and guards PSO validation in Nanite SW/HW dispatch loops. |
| `NaniteFixedBinMerge` | Nanite | Any | Merges Nanite fixed-function raster bins sharing identical pipeline state. |
| `NanitePixelShade` | Nanite | Any | Fail-closed 3,692-shader allowlist promoting non-derivative Nanite shading CS from 2x2 Quad Mode to Pixel Mode. |
| `LumenCardMarginCache` | Lumen | Any | Caches Lumen mesh-card margin bounds across unchanged frames with 4-card software prefetching. |
| `LumenPrimFast` | Lumen | Any | Accelerates Lumen scene primitive group bounds and mesh-card update traversal. |
| `GdfPendingDefer` | GDF | Any | Exact resident-mip snapshot comparison skipping redundant global distance-field clipmap recomposes. |
| `VTDirectUpdate2D` | VirtualTexture | Any | Eliminates redundant staging copies during 2D virtual texture page updates. |
| `VTResidencySIMD` | VirtualTexture | SSE2 | Vectorized SSE2 scan of virtual texture page residency tables. |
| `VTRefaultGuard` | VirtualTexture | Any | Stops UE 5.5 VT physical-pool false-eviction thrash with 0 MiB extra VRAM. |
| `IoScatterBlockCache` | Streaming | Any | Exact-input-verified Oodle decoded-block cache (auto-sizes 128/256/512 MiB by available RAM). |
| `IoStoreSyncScatter` | Streaming | Any | Executes ready IOStore block scatter inline on the caller instead of bouncing through worker queues. |
| `ChaosSweepSIMD` | Physics | SSE2 | Bit-exact branchless 128-bit SSE2 Chaos BVH sweep traversal with early filter masks and node prefetching. |
| `ChaosRaycastSIMD` | Physics | SSE2 | Bit-exact branchless 128-bit SSE2 Chaos BVH raycast traversal eliminating `__chkstk` overhead. |
| `ClothWorkerWriteback` | Cloth | Any | Offloads ChaosCloth `WriteSimulationData` to cloth workers and skips empty PhysicsField queries. |
| `ClothWorkerRefToLocal` | Cloth | Any | Skips dead `BoneTransforms` identity fills and offloads cloth `RefToLocal` computation to workers. |
| `ClothPointNormalsFast` | Cloth | AVX + FMA | Bit-exact (0 ULP) single-pass 128-bit FMA cloth face+vertex normals eliminating heap malloc/free. |
| `SkinLodBones` | Animation | Any | Computes `RefToLocal` matrices only for active LOD bones instead of full skeleton. |
| `SkinKeepCapacity` | Animation | Any | Retains pooled `ReferenceToLocal` `TArray` capacity instead of shrinking and reallocating every frame. |
| `SkinCSCopyRequired` | Animation | Any | Copies only LOD-required and extra bone component-space transforms into GPUSkin dynamic data. |
| `PPVolumeAabb` | Scene | Any | Skips precise Chaos collision checks for distant PostProcessVolumes outside `BlendRadius` via conservative AABB pre-test. |
| `HISMInverseCache` | Scene | Any | Exact 128-byte matrix-value + MXCSR cache for HISM dynamic gather inverse calls. |
| `MaterialRelevanceInlineModels` | Scene | Any | Eliminates temporary heap-allocated `{1, 4}` `TArray` in `UMaterialInterface::GetRelevance_Concurrent`. |
| `RVTOrderedFlagScan` | Scene | SSE2 | Scans scene primitive RVT membership flags 16 bytes at a time with SSE2 in exact primitive order. |
| `NoopVectorCtorOff` | GC | Any | Skips redundant zero-initialization loops on trivially constructible GC buffers. |
| `GCReferenceBatch` | GC | Any | Single-pass register bitmask validation and set-bit packing for GC reference batches. |
| `GCMarkSingleAtomic` | GC | Any | Fuses `MarkAsReachableInterlocked_ForGC` bit-clear and bit-set into one locked CAS. |
| `GCIncrementalReachability` | GC | Any | Enables UE native time-sliced GC reachability (`TimeLimitMs=1.5`) via compiled `TObjectPtr` barriers, eliminating GC traversal hitches. |
| `GCAssetClusters` | GC | Any | Enables UE native GC asset clustering to shrink the reachability graph and GC pause times. |
| `WorkerSpinShort` | Scheduling | Any | Reduces idle task-worker busy-spin iterations from 53 to 1 before sleeping, lowering core contention. |
| `ShaderSceneCullingBounds` | Shaders (DXIL) | Any | Runtime SM 6.6 DXIL rewrite of `ComputeExplicitCellBounds` (2 shaders) to a 1024-thread groupshared reduction (`0` ULP diffs). |
| `ShaderLumenPow2Div` | Shaders (DXIL) | Any | Runtime SM 6.6 DXIL rewrite of `ScreenProbeIntegrateCS` (12 shaders) replacing power-of-two integer division/modulo with shifts and masks. |
| `ShaderNaniteWPOLoopLDS` | Shaders (DXIL) | Any | Runtime SM 6.6 DXIL rewrite of `MicropolyRasterize` (147 shaders, UE 5.8.4 port) re-rolling WPO vertex loops and staging read-only uniforms to LDS (`104.9 -> 65.7` mean regs, `0/147` spills). |

## `[Optional]` (3 Trade-off or Experimental Patches, Default: `off`)

| Patch | Subsystem | Trade-off / Notes |
| --- | --- | --- |
| `DFShadowSinglePass` | D3D12 | Single-pass DF shadow object scatter using fixed 256 objects/tile capacity instead of dynamic 2-pass compaction. |
| `ListTimestampsOff` | D3D12 | Disables per-command-list GPU timestamp queries (+2-3% GPU FPS; breaks Dynamic Resolution and `stat gpu` overlays). |
| `TickBatch` | Scheduling | Experimental: batches opted-in zero-prerequisite GameThread ticks; shares one completion event per tick group and can reorder high-priority dependent ticks. |

## `[Platform]` (2 Hardware- / OS-Specific Lossless Patches, Default: `auto`)

| Patch | Subsystem | Auto-Enable Rule | What It Does |
| --- | --- | --- | --- |
| `NanitePersistentCull` | Nanite | NVIDIA GPUs | Enables UE's built-in single-pass persistent-threads Nanite hierarchy + cluster culling, removing ~40 GPU compute barriers/frame. |
| `FastMemcpyERMS` | Platform/Wine | Wine/Proton + ERMS CPU | Replaces `VCRUNTIME140.dll` `memcpy`/`memmove` IAT slots with SSE2 + hardware ERMS + 64B-aligned non-temporal stores (`movntdq` + `sfence`). Never activates on native Windows. |
