// ============================================================================
// Live-Disk-Patchable Electric Aether Weave Shader (`examples/sandbox/assets/shaders/live_fx.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, freq, intensity, 0.0)
//   - `kalpa_params[1]`: tint_rgba (default cyan vec4(0.20, 0.85, 1.0, 1.0))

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
    let freq = select(kalpa_params[0].y, 6.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.5, kalpa_params[0].z <= 0.0);

    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.20, 0.85, 1.0, 1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(max(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 1e-5), 2.4);

    var coord = in.world_position.xy * (freq * 0.5);
    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    coord = in.uv * freq;
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    // Animated diamond/hexagonal aether weave bands.
    let d1 = abs(fract(coord.x + coord.y + time * 0.45) - 0.5);
    let d2 = abs(fract(coord.x - coord.y - time * 0.35) - 0.5);
    let weave_band = 1.0 - smoothstep(0.04, 0.14, min(d1, d2));
    let hex_pulse = 0.5 + 0.5 * cos(coord.x * 3.14159265) * cos(coord.y * 3.14159265 + time * 1.8);

    let energy = (0.28 + 0.85 * weave_band + 0.32 * hex_pulse) * intensity;
    let rgb = tint.rgb * tex_mod.rgb * (energy + 1.15 * fresnel * intensity);
    let alpha = clamp(tint.a * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(rgb, alpha);
}
