// ============================================================================
// Chromatic Volumetric Hologram Shader (`examples/sandbox/assets/shaders/hologram.wesl`)
// ============================================================================
// `kalpa_params` (`ShaderUniforms::params`) slot convention:
//   - `kalpa_params[0].x`: elapsed time in seconds
//   - `kalpa_params[0].y`: horizontal scanline frequency (default `48.0`)
//   - `kalpa_params[0].z`: overall glow intensity multiplier (default `1.9`)
//   - `kalpa_params[1]`:   linear RGBA hologram tint (default cyan)

import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let density = select(kalpa_params[0].y, 48.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.9, kalpa_params[0].z <= 0.0);
    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.15, 0.85, 1.0, 0.88), dot(raw_tint, raw_tint) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let fresnel = pow(max(1.0 - ndotv, 1e-5), 2.3);
    let rim_sharp = pow(max(1.0 - ndotv, 1e-5), 5.0);

    // Chromatic thin-film dispersion along silhouette rim.
    let prism_r = pow(max(1.0 - ndotv, 1e-5), 1.85);
    let prism_g = fresnel;
    let prism_b = pow(max(1.0 - ndotv, 1e-5), 3.1);
    let chroma = vec3<f32>(
        mix(tint.r, 0.92, prism_r * 0.45),
        mix(tint.g, 1.0, prism_g * 0.35),
        mix(tint.b, 1.0, prism_b * 0.65),
    );

    // Dual-frequency holographic scanlines + rising energy sweep + subtle hex interference.
    let wp = in.world_position.xyz;
    let fine_scan = 0.70 + 0.30 * smoothstep(-0.35, 0.65, sin(wp.y * density - time * 7.5));
    let sweep_band = pow(0.5 + 0.5 * sin(wp.y * 2.6 - time * 2.4), 5.0);
    let micro_grid = abs(sin((wp.x + wp.z) * 18.0 + time * 1.2)) * abs(sin(wp.y * 18.0 - time * 1.6));
    let lattice = smoothstep(0.72, 0.96, micro_grid) * 0.35;
    let pulse = 0.90 + 0.10 * sin(time * 3.8);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    // HDR bloom peaks on rim and sweep line.
    let core_glow = (0.18 + 1.45 * fresnel + 1.15 * rim_sharp + 0.65 * sweep_band + lattice) * fine_scan * pulse * intensity;
    let rgb = chroma * tex_mod.rgb * core_glow + vec3<f32>(0.35, 0.95, 1.0) * (rim_sharp * 0.95 + sweep_band * 0.45);
    let alpha = clamp(tint.a * tex_mod.a * (0.24 + 0.76 * fresnel + 0.25 * sweep_band) * fine_scan, 0.0, 1.0);
    return vec4<f32>(rgb, alpha);
}
