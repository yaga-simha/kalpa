// ============================================================================
// Volumetric Undulating Aurora Curtain Fragment Shader (`shaders/aurora_frag.wesl`)
// ============================================================================
// Designed for `AlphaMode::Add` (`alpha_mode: 3_u8`) over physical twilight skies.
// `kalpa_params[0]`: (time, wave_amp, intensity, freq)
// `kalpa_params[1]`: low_color_rgba (vibrant emerald/cyan lower fringe)
// `kalpa_params[2]`: high_color_rgba (electric violet/magenta upper rays)

import bevy_pbr::render::forward_io::VertexOutput;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let intensity = select(kalpa_params[0].z, 1.35, kalpa_params[0].z <= 0.0);

    let raw_lo = kalpa_params[1];
    let col_lo = select(raw_lo.rgb, vec3<f32>(0.05, 1.15, 0.68), dot(raw_lo, raw_lo) <= 0.0001);
    let raw_hi = kalpa_params[2];
    let col_hi = select(raw_hi.rgb, vec3<f32>(0.55, 0.16, 1.15), dot(raw_hi, raw_hi) <= 0.0001);

    var uv = vec2<f32>(0.5, 0.5);
@if(VERTEX_UVS_A) {
    uv = in.uv;
}

    // Multi-frequency vertical shimmering curtain rays
    let sway = sin(uv.x * 8.5 + time * 0.65) * 0.12 + cos(uv.x * 16.0 - time * 0.45) * 0.06;
    let ray1 = 0.5 + 0.5 * sin(uv.x * 34.0 + sway * 18.0 - time * 1.15);
    let ray2 = 0.5 + 0.5 * sin(uv.x * 68.0 - time * 1.85 + uv.y * 2.4);
    let ray3 = 0.5 + 0.5 * cos(uv.x * 15.0 + time * 0.52);
    let streaks = pow(ray1 * 0.58 + ray2 * 0.42, 2.4) * (0.35 + 0.65 * ray3);

    // Crisp luminous bottom edge sweeping softly upward into space
    let edge_x = smoothstep(0.0, 0.15, uv.x) * smoothstep(1.0, 0.85, uv.x);
    let bottom_band = smoothstep(0.02, 0.16, uv.y) * exp(-max(uv.y - 0.14, 0.0) * 2.4);
    let upper_veil = smoothstep(0.05, 0.22, uv.y) * pow(clamp(1.0 - uv.y, 0.0, 1.0), 1.45);
    let envelope = edge_x * (bottom_band * 1.35 + upper_veil * 0.75);

    let grad = mix(col_lo, col_hi, smoothstep(0.14, 0.72, uv.y));
    let rgb = grad * envelope * (0.28 + 1.65 * streaks) * intensity;
    let alpha = clamp(envelope * (0.25 + 0.75 * streaks), 0.0, 1.0);

    return vec4<f32>(rgb, alpha);
}
