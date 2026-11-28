// ============================================================================
// Stylized Cel-Shaded + Fresnel Rim Fragment Shader (`examples/sandbox/assets/shaders/toon_rim.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, rim_power, hit_flash, 0.0)
//   - `kalpa_params[1]`: base_tint_rgba (default vec4(1.0))
//   - `kalpa_params[2]`: rim_color_rgba (default vec4(0.2, 0.85, 1.0, 1.0))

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
    let rim_power = select(kalpa_params[0].y, 2.5, kalpa_params[0].y <= 0.0);
    let hit_flash = clamp(kalpa_params[0].z, 0.0, 1.0);

    let raw_tint = kalpa_params[1];
    let base_tint = select(raw_tint, vec4<f32>(1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let raw_rim = kalpa_params[2];
    let rim_color = select(raw_rim, vec4<f32>(0.2, 0.85, 1.0, 1.0), dot(raw_rim, raw_rim) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);

    let key_raw = vec3<f32>(0.55, 0.85, 0.45);
    let l = key_raw / max(length(key_raw), 1e-5);
    let ndotl = dot(n, l);

    // Three-step cel shading bands with slight anti-aliased edge.
    let cel = 0.28 + 0.34 * smoothstep(-0.06, 0.04, ndotl) + 0.38 * smoothstep(0.42, 0.52, ndotl);

    // View-dependent Fresnel rim with subtle shimmer.
    let fresnel = pow(max(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 1e-5), rim_power);
    let rim_pulse = 0.92 + 0.08 * sin(time * 3.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let lit_rgb = base_tint.rgb * tex_mod.rgb * cel + rim_color.rgb * (fresnel * rim_color.a * rim_pulse);
    let final_rgb = mix(lit_rgb, vec3<f32>(1.0, 1.0, 1.0), hit_flash);
    let alpha = clamp(base_tint.a * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(final_rgb, alpha);
}
