# recwgpu

CPU software rendering backend for [wgpu](https://github.com/gfx-rs/wgpu) 31,
implementing wgpu's `custom` backend traits so any wgpu application can run
without a GPU: `let instance = recwgpu::new_instance(recwgpu::Config::default());`
or `recwgpu::new_instance_default()`.

No GPU drivers required (no Vulkan/Metal/DX12, no llvmpipe/WARP). Rendering is
a Naga-IR interpreter (vertex/fragment/compute, texture sampling, depth/
stencil, blending) feeding a band-parallel rasterizer with SIMD u8 blending
via fearless_simd (SSE4.2/AVX2/AVX-512 on x86, NEON on ARM, wasm128 on wasm).
Fast paths: statically-proven solid-colour spans and probe-verified interior
spans for saturating (SDF-style) shaders fill spans with SIMD blends, and
2x2-quad tile execution shares derivative evaluations between neighbours.
A Naga-to-Cranelift JIT tier (`src/jit.rs`, cranelift 0.132) compiles
vertex/fragment entries that use a supported subset (no globals, textures,
atomics or storage writes; derivatives only via the tile path) to native
code with a uniform packet ABI, falling back to the interpreter otherwise;
disable with `RECWGPU_DISABLE_JIT=1`. Everything else runs through the
interpreter per pixel.

Verified against real Repose scenes (rects, text, SDF shapes) and Repame
view2d/view3d golden tests (7/8 lighting goldens pass; one differs by
0.57% vs a 0.5% tolerance at light-disc edges), plus differential tests
against a real GPU for BC6H/BC7 decoding (all modes) and for the span/tile
fast paths (byte-identical to the interpreter).

Performance: on a 1280x720 scene of 4000 SDF quads (the bench shader is
JIT-eligible and interval-certifies at the whole-triangle level),
recwgpu measures ~50-75 ms/frame auto-threaded (~110-135 ms
single-thread) vs ~1-2 ms on GPU and ~45 ms for vello_cpu solid rects
(the vello comparison draws plain solid rects without SDF evaluation).
Interior fills are available two ways: probe-verified spans and
interval-proven spans (an abstract interpreter propagates value
intervals and per-axis derivative bounds and certifies constant
output, e.g. saturated smoothstep interiors and exteriors, skipping
per-pixel execution entirely). Interval certification runs once per
triangle over its bounding box; for shaders or triangles it cannot
certify, per-pixel JIT tile execution remains the cost floor.
`examples/bench.rs` reproduces the numbers.

The Repose showcase scene (134 nodes, 1280x800, offscreen through
recwgpu) measures ~35-55 ms/frame auto-threaded (~75-110 ms
single-thread, load-dependent) vs ~8 ms on GPU; 99.59% of output
bytes match a real-GPU render exactly, with most of the remainder at
2px border edges. `examples/repose_showcase_bench.rs` reproduces it
(`SHOWCASE_REAL=1` renders through the real backend for comparison).

Limitations:

- MSAA textures are accepted and rendered at a single sample (sample 0
  plane); resolve copies sample 0 and alpha-to-coverage is ignored, so
  there is no AA benefit — output is aliased rather than rejected.
  Clears fill all sample planes and `textureLoad` honours the sample
  index.
- BC1-BC7 textures decode (`TEXTURE_COMPRESSION_BC` is advertised);
  ETC2/ASTC formats are not advertised and do not decode.
- External textures (e.g. DMA-BUF import) are unsupported stubs that
  sample as a 1x1 dummy; bind them as ordinary textures instead.
- Mesh-task and ray-tracing pipelines are unsupported stubs (logged);
  draws through them produce no output.
- Pipeline caches always report an empty blob (permanent cache miss);
  parsed shader modules are shared across pipelines, so there is no
  recompile cost to cache against.
- Multiplanar video formats must be bound as separate plane textures
  (as Repose does); single-texture multiplanar layouts are not handled.
- Timestamp and occlusion queries are implemented (real elapsed
  timestamps; `begin_occlusion_query` segments honoured) — note
  occlusion counting uses the rasterizer's >=0 barycentric fill rule,
  so pixels on shared triangle edges count once per covering triangle.
- Compute workgroups with barriers or atomics execute one thread per
  invocation from a persistent pool (workgroup/subgroup/storage/texture
  barriers synchronized; subgroup ballot/gather/reduce/scan collectives
  implemented at subgroup size 32). Buffer/image atomics are serialized
  through one lock. Dispatches without barriers run sequentially.

Upstream blocker (worked around): `wgpu::CreateSurfaceError` and
`MapRangeError` have no constructors on stock wgpu 31, so a custom backend
cannot gracefully refuse an unsupported surface target or bad buffer
mapping. Cargo.toml therefore patches wgpu to
mlm-games/wgpu@custom-error-constructors (PR gfx-rs/wgpu#11421) until that
merges and is released; remove the `[patch.crates-io]` section then.

Blend kernel formulas adapted from vello_cpu's lowp compose/blend
(linebender/vello, Copyright 2025 the Vello Authors, Apache-2.0 OR MIT;
taken under MIT). vello_common is used as a library dependency.
