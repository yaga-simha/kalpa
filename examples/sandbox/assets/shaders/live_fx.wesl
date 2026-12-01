// ============================================================================
// Live-Swappable Electric Aether Circuitry Shader (`examples/sandbox/assets/shaders/live_fx.wesl`)
// ============================================================================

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
    let freq = select(kalpa_params[0].y, 5.5, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.65, kalpa_params[0].z <= 0.0);
    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.20, 0.88, 1.0, 1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let fresnel = pow(max(1.0 - ndotv, 1e-5), 2.3);

    // Energy weave + flowing current pulse bands.
    let p = in.world_position.xyz * freq;
    let diag_a = abs(fract(p.x + p.y - time * 0.55) - 0.5);
    let diag_b = abs(fract(p.z - p.y + time * 0.42) - 0.5);
    let weave = 1.0 - smoothstep(0.035, 0.13, min(diag_a, diag_b));
    let surge = pow(0.5 + 0.5 * sin(in.world_position.y * 4.5 - time * 3.6), 4.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let base_lit = 0.25 + 0.55 * clamp(dot(n, normalize(vec3<f32>(0.4, 0.85, 0.35))), 0.0, 1.0);
    let glow = (base_lit + 1.05 * weave + 1.55 * fresnel + 0.75 * surge) * intensity;
    let rgb = tint.rgb * tex_mod.rgb * glow + vec3<f32>(0.22, 0.78, 1.0) * (weave * 0.6 + fresnel * 0.55);
    return vec4<f32>(rgb, clamp(tint.a * tex_mod.a, 0.0, 1.0));
}
