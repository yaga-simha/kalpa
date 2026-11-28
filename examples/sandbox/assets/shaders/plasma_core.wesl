// ============================================================================
// Domain-Warped Plasma / Portal Fragment Shader (`examples/sandbox/assets/shaders/plasma_core.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, freq, intensity, 0.0)
//   - `kalpa_params[1]`: color_a_rgba (default orange vec4(1.0, 0.35, 0.08, 1.0))
//   - `kalpa_params[2]`: color_b_rgba (default gold vec4(1.0, 0.88, 0.25, 1.0))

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
    let freq = select(kalpa_params[0].y, 2.8, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.6, kalpa_params[0].z <= 0.0);

    let raw_a = kalpa_params[1];
    let color_a = select(raw_a, vec4<f32>(1.0, 0.35, 0.08, 1.0), dot(raw_a, raw_a) <= 0.0001);

    let raw_b = kalpa_params[2];
    let color_b = select(raw_b, vec4<f32>(1.0, 0.88, 0.25, 1.0), dot(raw_b, raw_b) <= 0.0001);

    // Length-guarded normal and view vectors for Fresnel rim.
    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(max(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 1e-5), 2.2);

    // Two-stage trigonometric domain warping.
    let p0 = in.world_position.xyz * freq;
    let w1 = vec3<f32>(
        sin(p0.y * 1.7 + time * 1.4),
        sin(p0.z * 1.9 - time * 1.1),
        sin(p0.x * 1.5 + time * 1.6),
    );
    let p1 = p0 + w1 * 0.65;
    let w2 = vec3<f32>(
        cos(p1.z * 2.3 - time * 1.8),
        cos(p1.x * 2.1 + time * 1.3),
        cos(p1.y * 2.4 - time * 1.5),
    );
    let p2 = p1 + w2 * 0.45;

    let plasma = 0.5 + 0.5 * sin(p2.x + p2.y * 1.3 + p2.z * 0.9 + time * 2.0);
    let veins = pow(max(1.0 - abs(sin(p2.x * 1.5 - p2.y + time)), 1e-5), 3.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let blend = clamp(plasma * 0.72 + veins * 0.55, 0.0, 1.0);
    let core_rgb = mix(color_a.rgb, color_b.rgb, blend);
    let final_rgb = (core_rgb + color_b.rgb * (fresnel * 0.85)) * tex_mod.rgb * intensity;
    let alpha = clamp(mix(color_a.a, color_b.a, blend) * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(final_rgb, alpha);
}
