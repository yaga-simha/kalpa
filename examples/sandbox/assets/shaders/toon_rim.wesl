// ============================================================================
// Stylized 2026 Cel + Hemisphere + Specular Rim Shader (`examples/sandbox/assets/shaders/toon_rim.wesl`)
// ============================================================================
// Calibrated for AgX HDR: crisp graphic cel shadow bands, rich saturated surface
// colors, tight grazing Fresnel rim, and graphic specular highlight.
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, rim_power, hit_flash, 0.0)
//   - `kalpa_params[1]`: base_tint_rgba (default vec4(1.0))
//   - `kalpa_params[2]`: rim_color_rgba (default electric cyan)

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
    let rim_power = select(kalpa_params[0].y, 3.4, kalpa_params[0].y <= 0.0);
    let hit_flash = clamp(kalpa_params[0].z, 0.0, 1.0);

    let raw_tint = kalpa_params[1];
    let base_tint = select(raw_tint, vec4<f32>(1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let raw_rim = kalpa_params[2];
    let rim_color = select(raw_rim, vec4<f32>(0.18, 0.88, 1.0, 1.0), dot(raw_rim, raw_rim) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);

    let key_raw = vec3<f32>(0.55, 0.85, 0.45);
    let l = key_raw / max(length(key_raw), 1e-5);
    let ndotl = dot(n, l);

    // Three crisp stylized cel bands with deep shadow contrast
    let band1 = smoothstep(-0.06, 0.04, ndotl);
    let band2 = smoothstep(0.42, 0.50, ndotl);
    let cel_luma = 0.08 + 0.24 * band1 + 0.36 * band2;
    let shadow_tint = vec3<f32>(0.03, 0.05, 0.12) * (1.0 - band1);

    // Crisp anime Blinn-Phong specular glint
    let h = (l + v) / max(length(l + v), 1e-5);
    let spec = smoothstep(0.88, 0.94, clamp(dot(n, h), 0.0, 1.0)) * 0.48;

    // Tight high-contrast grazing Fresnel rim (never washes out the interior!)
    let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let fresnel = pow(max(1.0 - ndotv, 1e-5), max(rim_power, 3.0));
    let rim_edge = smoothstep(0.48, 0.82, fresnel);
    let rim_pulse = 0.88 + 0.12 * sin(time * 3.2);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let surface = base_tint.rgb * (0.25 + 0.75 * tex_mod.rgb);
    let shaded = surface * cel_luma + shadow_tint;
    let lit_rgb = shaded + vec3<f32>(1.0, 0.96, 0.90) * spec + rim_color.rgb * ((fresnel * 0.35 + rim_edge * 0.95) * rim_color.a * rim_pulse);
    let final_rgb = mix(lit_rgb, vec3<f32>(1.3, 1.4, 1.6), hit_flash);
    let alpha = clamp(base_tint.a * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(final_rgb, alpha);
}
