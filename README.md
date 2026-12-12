# recwgpu

CPU software rendering backend for [wgpu](https://github.com/gfx-rs/wgpu) 31,
implementing wgpu's `custom` backend traits so any wgpu application can run
without a GPU: `let instance = recwgpu::new_instance(recwgpu::Config::default());`
or `recwgpu::new_instance_default()`.

No GPU drivers required (no Vulkan/Metal/DX12, no llvmpipe/WARP). Rendering is
a Naga-IR interpreter (vertex/fragment/compute, texture sampling, depth/
stencil, blending) feeding a band-parallel rasterizer with SIMD u8 blending
via fearless_simd (SSE4.2/AVX2/AVX-512 on x86, NEON on ARM, wasm128 on wasm).
MSAA is advertised as 1 sample; BC-compressed textures are not decoded yet.

Verified against real Repose scenes (rects, text, SDF shapes) and Repame
view2d/view3d golden tests (7/8 lighting goldens pass; one differs by
0.57% vs a 0.5% tolerance at light-disc edges).

Performance: the interpreter is a correctness tier, not a fast path. On a
1280x720 scene of 4000 SDF quads it measures ~17 s/frame (auto threads) vs
~1.2 ms on GPU. Specialised fast paths (span fills, dual-number derivatives)
are future work; `examples/bench.rs` reproduces the numbers.

Upstream blocker (worked around): `wgpu::CreateSurfaceError` and
`MapRangeError` have no constructors on stock wgpu 31, so a custom backend
cannot gracefully refuse an unsupported surface target or bad buffer
mapping. Cargo.toml therefore patches wgpu to
mlm-games/wgpu@custom-error-constructors (PR gfx-rs/wgpu#11421) until that
merges and is released; remove the `[patch.crates-io]` section then.

Blend kernel formulas adapted from vello_cpu's lowp compose/blend
(linebender/vello, Copyright 2025 the Vello Authors, Apache-2.0 OR MIT;
taken under MIT). vello_common is used as a library dependency.
