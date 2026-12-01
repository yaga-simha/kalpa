// ============================================================================
// Architectural Studio Horizon Grid Shader (`examples/sandbox/assets/shaders/neon_grid.wesl`)
// ============================================================================
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, grid_scale, scroll_speed_z, line_width)
//   - `kalpa_params[1]`: line_color_rgba (default electric cyan)
//   - `kalpa_params[2]`: bg_color_rgba (default deep obsidian slate)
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
    let line_width = select(kalpa_params[0].w, 0.032, kalpa_params[0].w <= 0.0);

    let raw_line = kalpa_params[1];
    let line_color = select(raw_line, vec4<f32>(0.18, 0.86, 1.0, 1.0), dot(raw_line, raw_line) <= 0.0001);

    let raw_bg = kalpa_params[2];
    let bg_color = select(raw_bg, vec4<f32>(0.025, 0.032, 0.055, 1.0), dot(raw_bg, raw_bg) <= 0.0001);

    let pulse_center = kalpa_params[3].xy;
    let pulse_radius = kalpa_params[3].z;
    let pulse_intensity = max(kalpa_params[3].w, 0.0);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let is_xy = abs(n.z) > 0.5;
    let plane = select(in.world_position.xz, in.world_position.xy, is_xy);

    // Dual-tier anti-aliased major (every 4 cells) and minor grid lines.
    let minor_coord = vec2<f32>(plane.x, plane.y + time * scroll_speed_z) * grid_scale;
    let major_coord = minor_coord * 0.25;
    let fw_minor = max(fwidth(minor_coord), vec2<f32>(1e-4));
    let fw_major = max(fwidth(major_coord), vec2<f32>(1e-4));

    let minor_dist = abs(fract(minor_coord - 0.5) - 0.5);
    let major_dist = abs(fract(major_coord - 0.5) - 0.5);

    let half_w = line_width * 0.5;
    let minor_x = 1.0 - smoothstep(half_w, half_w + fw_minor.x * 1.4, minor_dist.x);
    let minor_z = 1.0 - smoothstep(half_w, half_w + fw_minor.y * 1.4, minor_dist.y);
    let minor_mask = clamp(max(minor_x, minor_z), 0.0, 1.0);

    let major_w = half_w * 0.55;
    let major_x = 1.0 - smoothstep(major_w, major_w + fw_major.x * 1.4, major_dist.x);
    let major_z = 1.0 - smoothstep(major_w, major_w + fw_major.y * 1.4, major_dist.y);
    let major_mask = clamp(max(major_x, major_z), 0.0, 1.0);

    // Subtle intersection dots at major grid vertices.
    let node_dist = length(major_dist);
    let node_dot = (1.0 - smoothstep(0.025, 0.055, node_dist)) * 0.9;

    // Soft glow halo around major lines.
    let halo = exp(-min(major_dist.x, major_dist.y) * 18.0) * 0.22;

    // Smooth radial vignette fading the floor seamlessly into the studio horizon.
    let radial_d = length(plane);
    let horizon_fade = 1.0 - smoothstep(5.5, 13.5, radial_d);

    // Subtle specular sheen along view angle for wet obsidian floor richness.
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let sheen = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 3.0) * 0.14;
    let center_pool = exp(-radial_d * radial_d * 0.045) * 0.12;

    // Radial shockwave pulse ring with trailing energy fade.
    let to_pulse = plane - pulse_center;
    let pulse_dist = max(length(to_pulse), 1e-5);
    let ring_delta = abs(pulse_dist - pulse_radius);
    let ring_width = max(0.32, line_width * 9.0);
    let ring = (1.0 - smoothstep(0.0, ring_width, ring_delta)) * pulse_intensity;
    let ring_trail = exp(-max(pulse_radius - pulse_dist, 0.0) * 1.4)
        * smoothstep(pulse_radius + 0.1, pulse_radius - 0.1, pulse_dist)
        * pulse_intensity * 0.28;

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let grid_energy = (minor_mask * 0.28 + major_mask * 0.85 + node_dot * 0.65 + halo) * horizon_fade;
    let floor_tint = bg_color.rgb + line_color.rgb * (sheen + center_pool) * horizon_fade;
    let accent_hi = mix(line_color.rgb, vec3<f32>(0.85, 0.96, 1.0), major_mask * 0.4 + node_dot * 0.5);
    let base_rgb = mix(floor_tint, accent_hi, clamp(grid_energy, 0.0, 1.0)) * tex_mod.rgb;
    let final_rgb = base_rgb + line_color.rgb * ((ring * 1.9 + ring_trail) * horizon_fade);
    let alpha = clamp(max(bg_color.a, clamp(grid_energy, 0.0, 1.0) * line_color.a + ring) * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(final_rgb, alpha);
}
