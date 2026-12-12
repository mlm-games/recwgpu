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
2x2-quad tile execution shares derivative evaluations between neighbours;
everything else runs through the interpreter per pixel.

Verified against real Repose scenes (rects, text, SDF shapes) and Repame
view2d/view3d golden tests (7/8 lighting goldens pass; one differs by
0.57% vs a 0.5% tolerance at light-disc edges), plus differential tests
against a real GPU for BC6H/BC7 decoding (all modes) and for the span/tile
fast paths (byte-identical to the interpreter).

Performance: the interpreter is a correctness tier, not a fast path. On a
1280x720 scene of 1000 SDF quads it measures ~3.4 s/frame auto-threaded
(~11 s single-thread) vs ~2 ms on GPU and ~12 ms for vello_cpu solid
rects; 4000 quads scale to roughly 14 s/frame. `examples/bench.rs`
reproduces the numbers. A Naga-to-native JIT tier would be needed to
approach interactive rates for arbitrary shaders; it is not implemented
(no Cranelift dependency is vendored).

Limitations:

- MSAA sample counts > 1 are rejected (format features de-advertise
  multisampling; an MSAA resolve copy exists but is unused).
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

Upstream blocker (worked around): `wgpu::CreateSurfaceError` and
`MapRangeError` have no constructors on stock wgpu 31, so a custom backend
cannot gracefully refuse an unsupported surface target or bad buffer
mapping. Cargo.toml therefore patches wgpu to
mlm-games/wgpu@custom-error-constructors (PR gfx-rs/wgpu#11421) until that
merges and is released; remove the `[patch.crates-io]` section then.

Blend kernel formulas adapted from vello_cpu's lowp compose/blend
(linebender/vello, Copyright 2025 the Vello Authors, Apache-2.0 OR MIT;
taken under MIT). vello_common is used as a library dependency.
