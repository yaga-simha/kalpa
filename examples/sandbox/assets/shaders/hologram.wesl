// ============================================================================
// Hologram Fragment Shader (`examples/sandbox/assets/shaders/hologram.wesl`)
// ============================================================================
//
// Intent:
//   Render a translucent, animated sci-fi hologram surface with Fresnel rim
//   highlighting, horizontal scanlines, and optional UV texture modulation—
//   editable live while the sandbox app is running.
//
// How it delivers:
//   1. Attached via cold component `SurfaceAssets { frag_shader: "shaders/hologram.wesl" }`
//      and specialized onto `AbstractMaterial` inside `KalpaShaderExt::specialize`.
//   2. Bevy `0.20.1` ships native WESL (`wesl@0.6.0`), so we import `VertexOutput`
//      and `view` cleanly and bind material resources via `@group(constants::MATERIAL_BIND_GROUP)`
//      — NEVER hardcode `@group(2)` or legacy `#{MATERIAL_BIND_GROUP}` syntax!
//   3. Saving edits to this file triggers Bevy's `AssetServer` hot-reload live in the sandbox.
//
// Constraints & Order of Operations:
//   - Bindings `@binding(100..=102)` must match `KalpaShaderExt` in `crates/kalpa_sync`.
//   - Normal and view vectors are length-guarded (`max(..., 1e-5)`) to avoid `NaN` on
//     degenerate geometry.
//   - Optional `in.uv` sampling is gated with `@if(VERTEX_UVS_A)` so meshes without UV
//     attributes still specialize cleanly.
//
// `kalpa_params` (`ShaderUniforms::params`) slot convention:
//   - `kalpa_params[0].x`: elapsed time in seconds (advanced in `update_shader_uniforms`)
//   - `kalpa_params[0].y`: horizontal scanline frequency (falls back to `48.0` if `<= 0`)
//   - `kalpa_params[0].z`: overall glow intensity multiplier (falls back to `1.8` if `<= 0`)
//   - `kalpa_params[1]`:   linear RGBA hologram tint (falls back to cyan `(0.15, 0.85, 1.0, 0.85)` if zero)
//
// Outcomes:
//   Outputs premultiplied-style bright rimmed RGB + alpha `[0, 1]` suitable for
//   `AlphaMode::Blend` (`SurfaceParams::alpha_mode = 2`).
//
// Example (`.kratu` attachment):
//   SurfaceParams { alpha_mode: 2 }
//   SurfaceAssets { frag_shader: "shaders/hologram.wesl" }
//   ShaderUniforms { params: [vec4(0.0, 48.0, 1.8, 0.0), vec4(0.15, 0.85, 1.0, 0.85)] }

import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

// Matches `KalpaShaderExt` in `crates/kalpa_sync/src/material.rs` (bindings 100..=102).
@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    // Unpack uniforms with safe defaults so entities without `ShaderUniforms` still render cleanly.
    let time = kalpa_params[0].x;
    let density = select(kalpa_params[0].y, 48.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.8, kalpa_params[0].z <= 0.0);
    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.15, 0.85, 1.0, 0.85), dot(raw_tint, raw_tint) <= 0.0001);

    // View-dependent Fresnel rim (stronger glow at grazing silhouette angles).
    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 2.5);

    // Animated horizontal scanlines, slow vertical sweep, and gentle brightness pulse.
    let wave = sin(in.world_position.y * density - time * 6.0);
    let scanlines = 0.65 + 0.35 * smoothstep(-0.3, 0.7, wave);
    let sweep = 0.85 + 0.15 * sin(in.world_position.y * 3.0 - time * 2.2);
    let pulse = 0.88 + 0.12 * sin(time * 3.5);

    // Optional texture modulation when the mesh provides UVs (`tex0` defaults to white 1x1 if unbound).
    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    // Combine core fill + bright Fresnel edge, modulated by scanlines and tint alpha.
    let glow = (0.22 + 1.35 * fresnel) * scanlines * sweep * pulse * intensity;
    let rgb = tint.rgb * tex_mod.rgb * glow;
    let alpha = clamp(tint.a * tex_mod.a * (0.3 + 0.7 * fresnel) * scanlines, 0.0, 1.0);
    return vec4<f32>(rgb, alpha);
}
