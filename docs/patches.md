# Patch reference

Each patch heading matches a switch in `EnginePatches.ini`. The default is **on** for
[General](#general) and [Platform](#platform), **off** for [Optional](#optional).
`Enabled=off` under `[General]` takes precedence over all three sections.

The plugin checks the game build, hardware requirements and expected code at each
patch site. If a check fails, the affected patch stays off. To see why a patch was
skipped, set `VerboseLogging=on` under `[Diagnostics]` and restart the game.

## General

[Direct3D 12](#direct3d-12) · [Nanite](#nanite) · [Lumen and distance fields](#lumen-and-distance-fields) ·
[Virtual textures](#virtual-textures) · [Streaming](#streaming) · [Physics and cloth](#physics-and-cloth) ·
[Compute shaders](#compute-shaders) · [Animation and scene](#animation-and-scene) ·
[Garbage collection and scheduling](#garbage-collection-and-scheduling)

### Direct3D 12

#### AllocInfoKeyFix

Unreal caches the memory requirements of textures and buffers. Uninitialized padding
can give two identical resource descriptions different cache keys. This clears the
padding before hashing so the second request can reuse the first answer.

#### ComputePsoCacheFast

Many draws ask whether the same compute pipeline state object (PSO) is ready.
A small cache keeps recent answers keyed by shader. Readers check a sequence counter
to detect concurrent writes and fall back to the engine lookup on a miss or conflict.

#### ScatterUploadKeepCap

The number of scattered buffer updates varies from frame to frame. Shrinking the
staging arrays after a quiet frame can force another allocation on the next busy one.
This keeps the space available while resetting the number of entries in use.

#### D3D12SRVResidencyDedup

When Unreal binds a shader resource view, it needs to keep the underlying resource
in GPU memory. The state tracking path already records that requirement. This skips
the second registration when building the view table.

#### PSOFirstUseGuard

The engine records the first frame that uses each pipeline. It can keep issuing
locked writes long after that frame. This checks for an unset counter first and
keeps the atomic update for competing first users. Requires `CMPXCHG16B` to install.

#### OneFramePsoInitCap

Each mesh pass keeps a per-frame table of minimal pipeline states that starts at
four entries and reallocates to 22 entries as soon as a fifth state is added.
Translucency passes routinely cross that threshold every frame. Starting at 22
entries eliminates that relocation while keeping element order, IDs and higher
growth unchanged.

### Nanite

#### NaniteCurrentHZBCull

Ordinary meshes can sit entirely behind Nanite geometry. This builds a hierarchical
depth buffer (HZB) from this frame's Nanite pass early enough to reject hidden
instances. The final depth, velocity and stencil passes keep their original order.

#### NaniteVisibleBins

Nanite groups work into bins for materials and raster states. Some bins have no
visible geometry in the camera or shadow view. A cached list of primitives per bin
lets the renderer stop at the first visible member and skip empty dispatches.

#### NaniteRasterBatch

Consecutive raster bins often use the same pipeline, pass and view. Both the
hardware and software raster loops reuse unchanged state between bins and still
account for the pipeline uses in the engine's statistics.

#### NaniteFixedBinMerge

A material can occupy a programmable raster bin even when its active features
need no custom vertex or pixel work. This checks the material flags and routes
eligible draws to the matching built-in fixed-function bin.

#### NanitePixelShade

Shading a 2×2 block can require extra pixels just to compute derivatives. For a
list of reviewed shaders that can run independently per pixel, Nanite uses pixel
mode. Unrecognized shaders keep the original quad mode.

#### NaniteUploadTwoWorkerNT

A burst of streamed geometry can create one copy task per page and occupy most
workers at once. Large batches are split by byte count between two workers, which
stream whole cache lines to the upload buffer. Small batches run inline. The engine
still waits for the copies and releases each read request.

### Lumen and distance fields

#### LumenCardMarginCache

Lumen stores surface lighting on small projections called mesh cards. After a
batch needs no updates, this records how far the camera can move before a distance
test could change. Small movements can skip the scan until the batch changes.

#### LumenPrimFast

Lumen also scans groups of scene objects to decide which surfaces need updates.
This reuses earlier distance decisions while they remain valid and checks several
bounds at once with SSE2 when it has to scan again.

#### GdfPendingDefer

A pending streaming request can trigger repeated rebuilds of the same region of
the global distance field. This compares the resident detail levels of the source
assets and defers redundant work while they stay unchanged. Missing or stale
snapshots send the work back through the normal update path.

### Virtual textures

#### VTDirectUpdate2D

Uploading a tile through an intermediate texture requires a lock, an unlock and
another copy. This updates the destination texture directly and accounts for the
tile border once when locating the source pixels.

#### VTResidencySIMD

Unreal counts how many virtual texture pages are resident when managing the
physical pool. This checks eight page entries together with SSE2 and counts the
matching bits in the result.

#### VTRefaultGuard

A visible tile can go long enough without feedback to be evicted, then immediately
displace another recently used tile when requested again. This tracks recent
evictions and can defer a repeat request until an older slot is available. The
texture can use a coarser resident mip in the meantime. New tiles keep the usual
eviction threshold.

### Streaming

#### IoScatterBlockCache

Different reads can request parts of the same compressed block. This caches the
decoded data and compares the full input bytes and encryption key before reuse.
The default cache size ranges from 128 MiB to 2 GiB based on total and available
RAM. Requires SSE4.1, AES-NI and AVX2.

#### IoStoreSyncScatter

Processing a ready block can take another trip through the worker queue. The I/O
dispatcher decompresses and distributes the data directly,
avoiding a worker wake-up while doing more work on the dispatcher itself.

### Physics and cloth

#### ChaosSweepSIMD

Sweeping a shape through the scene visits many boxes in the collision tree.
This tests box intersections with SSE2, checks collision filters before fetching
full object data and prefetches child nodes during traversal.

#### ChaosRaycastSIMD

Ray queries repeatedly test where a ray enters and leaves a box. This keeps the
calculations in double precision using SSE2 and avoids the large temporary stack
frame in the original traversal.

#### ClothWorkerWriteback

The game thread normally collects cloth results after simulation. Each worker
writes back its own results before signaling completion, so the game thread can
skip that step. Empty physics fields also skip a query when there is no data to clear.

#### ClothWorkerRefToLocal

Preparing the bone matrices needed by cloth can hold up the game thread. The cloth
worker calculates them as part of its simulation task. It also skips filling
temporary transforms with identity matrices just before they are overwritten.
Deferred calculations are cancelled immediately if a simulation tick is skipped,
and revalidated against the proxy and destination buffers before writing. Requires
CMPXCHG16B.

#### ClothPointNormalsFast

Calculating cloth normals in two passes allocates an array of face normals and
reads it back for each vertex. This accumulates the contributions as faces are
processed, preserving the arithmetic order. Requires AVX and FMA with OS support.

### Compute shaders

These switches affect compute shaders as Unreal creates them. The plugin checks
the shader structure and rewrites matching DXIL bytecode in memory. An unfamiliar
variant keeps its original code. Restart after changing these switches so already
created shaders pick up the change.

#### ShaderSceneCullingBounds

A cell with many chunks makes one group of threads iterate over them in sequence.
This spreads the chunks across 16 sets of lanes, then combines their minimum and
maximum coordinates in shared memory to produce one bounding box.

#### ShaderLumenPow2Div

Lumen uses integer division and remainder to locate probes in a grid. When the
divisor is a power of two, shifts and masks give the same answer. Other dimensions
keep the original division and remainder operations.

#### ShaderNaniteWPOLoopLDS

Nanite's software rasterizer repeats vertex deformation code for materials using
world position offset. This folds matching copies back into a loop and shares
values common to the whole thread group. Fewer temporary values need to be kept
in registers at the same time.

#### ShaderLumenGdfNormalHoist

Lumen samples the global distance field on both sides of each axis to estimate a
surface normal. This looks up all six pages first. If all are present, the GPU can
issue the six texture reads together. Missing pages keep the original guarded reads.

#### ShaderAllocaScalarize

Small local arrays in Lumen tracing shaders can end up in GPU memory when indexed
dynamically. For arrays whose elements are written once, this replaces lookups
with a selection among individual values the compiler can keep in registers.

### Animation and scene

#### SkinLodBones

A distant character's mesh may use only part of its skeleton. When building
skinning matrices, this visits the bones required by the active level of detail
(LOD) plus any extra bones requested by the engine. Duplicate indices are removed.

#### SkinKeepCapacity

Pooled animation buffers pass between characters with different skeleton sizes.
This lets a smaller skeleton reuse the buffer without shrinking it, leaving the
space available for the next larger one.

#### SkinCSCopyRequired

Preparing data for GPU skinning also involves copying component-space transforms.
This limits the copy to the active LOD's required and extra bones. It complements
`SkinLodBones`, which changes the matrix calculation itself.

#### PPVolumeAabb

Checking whether the camera is inside a post-processing volume can involve a
physics query. A cheap distance check against the enclosing box rules out volumes
beyond their blend radius. Nearby volumes still use the precise test.

#### HISMInverseCache

Drawing hierarchically instanced meshes can require the same inverse transform
many times. This reuses a successful, finite inverse only when the input matrix
and floating-point state match exactly.

#### MaterialRelevanceInlineModels

The engine allocates a temporary two-element array to test for two shading models
when deciding how to draw a material. A single bit mask tests the same pair without
allocating storage.

#### RVTOrderedFlagScan

When drawing a runtime virtual texture, most scene primitives may be irrelevant.
This checks 16 membership flags at once, skips empty runs and visits the remaining
primitives in their original order.

### Garbage collection and scheduling

#### NoopVectorCtorOff

Some scratch arrays call an empty constructor for every element. Turning this
patch **on** skips the loop only for the recognized empty constructor. Other
constructors still run.

#### GCReferenceBatch

The garbage collector filters batches of object references before tracing them.
This records valid entries in a bit mask during one pass and packs the selected
references into the work buffer in order.

#### GCMarkSingleAtomic

Marking an object reachable changes two flags in the same word. This combines
the changes in one atomic compare-and-swap and retries if another worker has
modified the word.

#### GCAssetClusters

Repeatedly tracing references between related objects adds work to each
collection. Unreal can group eligible cooked assets and static level actors into
clusters and track references between those groups.

#### GCIncrementalReachability

Unreal traces live objects across frames with a target of 1.5 ms per slice.
The post-collection `CleanupActors` scan skips garbage worlds. A reference to a
child can still keep an unloaded world alive while the next load needs its
package name. Once streaming has marked the package and its contents as garbage,
this patch uses Unreal's rename delegate and `TrashPackage` to free the name
for reuse. The collector still owns reclamation. Actor arrays and clusters
are left intact.

Set `GCIncrementalReachability=off` in `[General]` to disable both changes.

#### WorkerSpinShort

Idle task workers poll for new work before sleeping. This cuts the polling loop
from 53 rounds to one, leaving more CPU time for busy threads. A worker that has
already gone to sleep may need to wake up for the next task.

## Optional

These patches default to **off**. Some exchange memory for work elsewhere.
The lossy options can affect rendering, diagnostics or gameplay timing.

#### AkSwitchAsyncPreload

Spawning a character can block the game thread while it loads a Wwise audio
switch. This requests known switches asynchronously as the world loads and keeps
their handles until a world change or disable. Audio resources initialize earlier
and can stay in memory longer.

#### D3D12PoolRetention

Streaming bursts can arrive just after Unreal frees an empty buffer pool.
This keeps empty large upload pools for up to 7,200 frames while their combined
size is at most 192 MiB. Above that threshold, the usual 20-frame policy applies.
Default buffer and render graph pools are kept for 120 frames independently,
so 192 MiB is not a cap on total extra memory. Requires `CMPXCHG16B`.

#### D3D12LargeUploadL0

With Resizable BAR, CPU writes to a staging buffer can cross PCIe into video
memory. This requests write-combined system RAM for upload buffers of at least
9 MiB. The GPU then has to fetch the data across the bus, which can slow a
GPU-bound game. If the driver rejects the heap, the original request is retried.

#### DFShadowSinglePass

**Lossy.** Distance-field shadows normally count objects before packing their
indices into tiles. This skips the counting pass and gives each tile a fixed
capacity of 256 objects by default. Dense tiles can lose shadow casters.

#### ListTimestampsOff

**Lossy.** Turning this **on** removes the GPU timestamp queries at the start
and end of each command list. Dynamic resolution and the `stat gpu` profiler
depend on those timings. Leave it off if you use either feature.

#### TickBatch

**Lossy.** The game can schedule many small updates as separate tasks. This
groups eligible game-thread ticks that allow batching and have no prerequisites.
The group shares a completion event, which can change when dependent updates run.

## Platform

These patches default to **on** and require a compatible system.

#### NanitePersistentCull

Nanite normally issues separate dispatches as it walks the geometry hierarchy.
This uses Unreal's persistent workers to process hierarchy nodes and clusters
in one pass. It requires an **NVIDIA primary display adapter**. If the vendor is
unknown, the patch stays off. On hybrid systems the display adapter can differ
from the GPU rendering the game.

#### FastMemcpyERMS

On **Wine or Proton with an ERMS-capable CPU**, this redirects the game's
`memcpy` and `memmove` imports. The replacement selects between short vector
copies, hardware string moves and streaming stores for large buffers. Native
Windows keeps its own runtime routines.
