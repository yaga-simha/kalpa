// ============================================================================
// Synthwave / Arena Floor Neon Grid Shader (`examples/sandbox/assets/shaders/neon_grid.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, grid_scale, scroll_speed_z, line_width)
//   - `kalpa_params[1]`: line_color_rgba (default cyan vec4(0.15, 0.85, 1.0, 1.0))
//   - `kalpa_params[2]`: bg_color_rgba (default vec4(0.03, 0.04, 0.09, 1.0))
//   - `kalpa_params[3]`: (pulse_x, pulse_z, pulse_radius, pulse_intensity)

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
    let grid_scale = select(kalpa_params[0].y, 1.0, kalpa_params[0].y <= 0.0);
    let scroll_speed_z = kalpa_params[0].z;
    let line_width = select(kalpa_params[0].w, 0.05, kalpa_params[0].w <= 0.0);

    let raw_line = kalpa_params[1];
    let line_color = select(raw_line, vec4<f32>(0.15, 0.85, 1.0, 1.0), dot(raw_line, raw_line) <= 0.0001);

    let raw_bg = kalpa_params[2];
    let bg_color = select(raw_bg, vec4<f32>(0.03, 0.04, 0.09, 1.0), dot(raw_bg, raw_bg) <= 0.0001);

    let pulse_center = kalpa_params[3].xy;
    let pulse_radius = kalpa_params[3].z;
    let pulse_intensity = max(kalpa_params[3].w, 0.0);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let is_xy = abs(n.z) > 0.5;
    let plane = select(in.world_position.xz, in.world_position.xy, is_xy);
    let grid_coord = vec2<f32>(plane.x, plane.y + time * scroll_speed_z) * grid_scale;

    // Anti-aliased grid lines computed unconditionally in uniform control flow.
    let fw = max(fwidth(grid_coord), vec2<f32>(1e-4));
    let cell_dist = abs(fract(grid_coord - 0.5) - 0.5);
    let half_w = line_width * 0.5;
    let gx = 1.0 - smoothstep(half_w, half_w + fw.x * 1.5, cell_dist.x);
    let gz = 1.0 - smoothstep(half_w, half_w + fw.y * 1.5, cell_dist.y);
    let grid_mask = clamp(max(gx, gz), 0.0, 1.0);

    // Subtle neon halo around lines.
    let nearest_cell = min(cell_dist.x, cell_dist.y);
    let halo = exp(-nearest_cell * 12.0) * 0.25;

    // Gentle distance attenuation so far horizons avoid moire shimmer.
    let to_view = view.world_position - in.world_position.xyz;
    let view_dist = max(length(to_view), 1e-5);
    let dist_fade = 1.0 / (1.0 + view_dist * 0.004);

    // Radial pulse ring centered at (pulse_x, pulse_z).
    let to_pulse = plane - pulse_center;
    let pulse_dist = max(length(to_pulse), 1e-5);
    let ring_delta = abs(pulse_dist - pulse_radius);
    let ring_width = max(0.35, line_width * 6.0);
    let ring = (1.0 - smoothstep(0.0, ring_width, ring_delta)) * pulse_intensity;

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let line_mix = clamp((grid_mask + halo) * dist_fade, 0.0, 1.0);
    let base_rgb = mix(bg_color.rgb, line_color.rgb, line_mix) * tex_mod.rgb;
    let final_rgb = base_rgb + line_color.rgb * (ring * 1.4);
    let alpha = clamp(max(bg_color.a, line_mix * line_color.a + ring) * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(final_rgb, alpha);
}
