// ============================================================================
// Frosted Glass & Animated Specular Sweep UI Badge (`examples/sandbox/assets/shaders/ui_badge.wesl`)
// ============================================================================

import bevy_ui_render::ui_vertex_output::UiVertexOutput;

@group(1) @binding(0)
var<uniform> color: vec4<f32>;
@group(1) @binding(1)
var<uniform> params: array<vec4<f32>, 8>;

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let time = params[0].x;
    let accent = select(vec3<f32>(0.22, 0.84, 1.0), params[1].rgb, any(params[1].rgb != vec3<f32>(0.0)));

    // Subtle vertical glass sheen gradient.
    let glass = mix(color.rgb * 1.25, color.rgb * 0.72, uv.y);

    // Travelling diagonal specular highlight sweep.
    let sweep_pos = fract(time * 0.35) * 2.4 - 0.7;
    let diag = (uv.x * 0.85 + uv.y * 0.35) - sweep_pos;
    let sweep = exp(-diag * diag * 42.0) * 0.42;

    // Crisp illuminated border rim.
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let rim = 1.0 - smoothstep(0.0, 0.085, edge);
    let rim_glow = exp(-edge * 16.0) * 0.35;

    let rgb = mix(glass, accent, clamp(rim * 0.8 + rim_glow, 0.0, 1.0)) + mix(accent, vec3<f32>(1.0), 0.65) * sweep;
    return vec4<f32>(rgb, color.a);
}
