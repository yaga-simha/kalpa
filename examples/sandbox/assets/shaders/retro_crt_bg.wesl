// ============================================================================
// Scrolling 2D Starfield / Nebula CRT Backdrop (`examples/sandbox/assets/shaders/retro_crt_bg.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, scroll_speed, star_density, 0.0)
//   - `kalpa_params[1]`: top_color_rgba
//   - `kalpa_params[2]`: bottom_color_rgba

import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let shifted = p3 + dot(p3, vec3<f32>(p3.y + 33.33, p3.z + 33.33, p3.x + 33.33));
    return fract((shifted.x + shifted.y) * shifted.z);
}

fn star_layer(uv: vec2<f32>, scale: f32, time: f32, threshold: f32) -> f32 {
    let scaled = uv * scale;
    let id = floor(scaled);
    let gv = fract(scaled) - 0.5;
    let rnd = hash21(id);
    if (rnd < threshold) {
        return 0.0;
    }
    let offset = vec2<f32>(fract(rnd * 37.13) - 0.5, fract(rnd * 91.7) - 0.5) * 0.65;
    let d = max(length(gv - offset), 1e-5);
    let twinkle = 0.65 + 0.35 * sin(time * 4.5 + rnd * 42.0);
    return smoothstep(0.14, 0.015, d) * twinkle;
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let scroll_speed = select(kalpa_params[0].y, 0.14, kalpa_params[0].y <= 0.0);
    let star_density = select(kalpa_params[0].z, 18.0, kalpa_params[0].z <= 0.0);

    let raw_top = kalpa_params[1];
    let top_color = select(raw_top, vec4<f32>(0.02, 0.03, 0.11, 1.0), dot(raw_top, raw_top) <= 0.0001);

    let raw_bot = kalpa_params[2];
    let bottom_color = select(raw_bot, vec4<f32>(0.09, 0.02, 0.16, 1.0), dot(raw_bot, raw_bot) <= 0.0001);

    // Length-guarded view reference to keep uniform bindings consistent.
    let to_view = view.world_position - in.world_position.xyz;
    let _view_dist = max(length(to_view), 1e-5);

    var uv = fract(in.world_position.xy * 0.04 + 0.5);
    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    tex_mod = textureSample(tex0, sampler0, uv);
}

    // Vertical gradient + gentle nebula wash.
    let grad = mix(top_color.rgb, bottom_color.rgb, clamp(uv.y, 0.0, 1.0));
    let neb_wave = 0.5 + 0.5 * sin(uv.x * 5.0 + sin(uv.y * 4.0 + time * 0.35) + time * 0.25);
    let neb_color = mix(top_color.rgb, bottom_color.rgb, 0.5) * (neb_wave * 0.42);

    // Two parallax scrolling star layers.
    let uv_far = vec2<f32>(uv.x, uv.y + time * scroll_speed * 0.35);
    let uv_near = vec2<f32>(uv.x + 0.37, uv.y + time * scroll_speed);
    let stars_far = star_layer(uv_far, star_density * 1.6, time, 0.78) * 0.65;
    let stars_near = star_layer(uv_near, star_density, time + 3.1, 0.84) * 1.15;

    // Subtle CRT scanline texture.
    let crt_scan = 0.92 + 0.08 * sin(in.position.y * 1.6);

    let star_rgb = vec3<f32>(0.85, 0.94, 1.0) * (stars_far + stars_near);
    let rgb = (grad + neb_color + star_rgb) * tex_mod.rgb * crt_scan;
    let alpha = clamp(mix(top_color.a, bottom_color.a, clamp(uv.y, 0.0, 1.0)) * tex_mod.a, 0.0, 1.0);

    return vec4<f32>(rgb, alpha);
}
