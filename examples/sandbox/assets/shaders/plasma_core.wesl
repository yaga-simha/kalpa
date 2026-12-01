// ============================================================================
// Incandescent Domain-Warped Plasma Core (`examples/sandbox/assets/shaders/plasma_core.wesl`)
// ============================================================================
// Calibrated for Bevy 0.20.1 AgX HDR tonemapping: deep obsidian/indigo interior
// contrast with crisp incandescent filament veins and luminous Fresnel corona.
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, freq, intensity, 0.0)
//   - `kalpa_params[1]`: color_a_rgba (deep plasma hue)
//   - `kalpa_params[2]`: color_b_rgba (hot filament hue)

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
    let intensity = select(kalpa_params[0].z, 1.35, kalpa_params[0].z <= 0.0);

    let raw_a = kalpa_params[1];
    let color_a = select(raw_a, vec4<f32>(0.95, 0.20, 0.04, 1.0), dot(raw_a, raw_a) <= 0.0001);

    let raw_b = kalpa_params[2];
    let color_b = select(raw_b, vec4<f32>(1.0, 0.78, 0.18, 1.0), dot(raw_b, raw_b) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let ndotv = clamp(abs(dot(n, v)), 0.0, 1.0);
    let fresnel = pow(max(1.0 - ndotv, 1e-5), 2.8);

    // Three-octave trigonometric domain warping for organic fluid turbulence.
    let p0 = in.world_position.xyz * freq;
    let w1 = vec3<f32>(
        sin(p0.y * 1.7 + time * 1.3),
        sin(p0.z * 1.9 - time * 1.1),
        sin(p0.x * 1.5 + time * 1.5),
    );
    let p1 = p0 + w1 * 0.65;
    let w2 = vec3<f32>(
        cos(p1.z * 2.4 - time * 1.8),
        cos(p1.x * 2.2 + time * 1.4),
        cos(p1.y * 2.6 - time * 1.6),
    );
    let p2 = p1 + w2 * 0.45;
    let w3 = vec3<f32>(
        sin(p2.x * 3.8 + time * 2.4),
        cos(p2.y * 3.6 - time * 2.1),
        sin(p2.z * 4.0 + time * 1.9),
    );
    let p3 = p2 + w3 * 0.22;

    let body = 0.5 + 0.5 * sin(p3.x + p3.y * 1.25 + p3.z * 0.95 + time * 1.8);
    let ridge1 = pow(max(1.0 - abs(sin(p2.x * 1.6 - p2.y + time)), 1e-5), 4.6);
    let ridge2 = pow(max(1.0 - abs(cos(p3.z * 1.9 + p3.x - time * 1.4)), 1e-5), 5.4);
    let veins = clamp(ridge1 * 0.78 + ridge2 * 0.62, 0.0, 1.0);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    // High-contrast blackbody ramp: dark obsidian core -> rich hue_a -> incandescent veins
    let shadow_core = color_a.rgb * 0.04;
    let mid_rgb = mix(shadow_core, color_a.rgb * 0.42, smoothstep(0.18, 0.82, body));
    let hot_rgb = mix(mid_rgb, color_b.rgb * 1.15, clamp(veins * 1.15, 0.0, 1.0));
    let white_hot = vec3<f32>(1.0, 0.95, 0.85) * smoothstep(0.72, 0.98, veins) * 0.95;
    let corona = mix(color_a.rgb, color_b.rgb, 0.55) * (fresnel * 1.05);

    let final_rgb = (hot_rgb + white_hot + corona) * tex_mod.rgb * (0.45 + 0.35 * intensity);
    let alpha = clamp(mix(color_a.a, color_b.a, veins) * tex_mod.a, 0.0, 1.0);
    return vec4<f32>(final_rgb, alpha);
}
