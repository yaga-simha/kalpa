// ============================================================================
// UI Badge Fragment Shader (`examples/sandbox/assets/shaders/ui_badge.wesl`)
// ============================================================================
// Custom Bevy 0.20.1 `AbstractUiMaterial` fragment shader imported with
// `bevy_ui_render::ui_vertex_output::UiVertexOutput` for UI cards & badges.

import bevy_ui_render::ui_vertex_output::UiVertexOutput;

@group(1) @binding(0)
var<uniform> color: vec4<f32>;
@group(1) @binding(1)
var<uniform> params: array<vec4<f32>, 8>;

@fragment
fn fragment(in: UiVertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let time = params[0].x;
    let pulse = 0.5 + 0.5 * sin(time * 3.0 + uv.x * 6.28318);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let rim = 1.0 - smoothstep(0.0, 0.14, edge);
    let accent = select(vec3<f32>(0.24, 0.68, 0.96), params[1].rgb, any(params[1].rgb != vec3<f32>(0.0)));
    let rgb = mix(color.rgb, accent, rim * 0.65 + pulse * 0.15);
    return vec4<f32>(rgb, color.a);
}
