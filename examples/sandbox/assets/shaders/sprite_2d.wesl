// ============================================================================
// 2D Pixel-Art & Sprite-Sheet Fragment Shader (`examples/sandbox/assets/shaders/sprite_2d.wesl`)
// ============================================================================
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (col, row, cols, rows) — if cols <= 0 or rows <= 0, uses full [0, 1] UV
//   - `kalpa_params[1]`: tint_rgba (falls back to vec4(1.0) if zero)
//   - `kalpa_params[2]`: (flash_amt, emissive_boost, time, scanline_strength)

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
    let raw_atlas = kalpa_params[0];
    let use_atlas = raw_atlas.z > 0.0 && raw_atlas.w > 0.0;
    let col = select(0.0, raw_atlas.x, use_atlas);
    let row = select(0.0, raw_atlas.y, use_atlas);
    let cols = select(1.0, raw_atlas.z, use_atlas);
    let rows = select(1.0, raw_atlas.w, use_atlas);

    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(1.0), dot(raw_tint, raw_tint) <= 0.0001);

    let flash_amt = clamp(kalpa_params[2].x, 0.0, 1.0);
    let emissive_boost = max(kalpa_params[2].y, 0.0);
    let time = kalpa_params[2].z;
    let scanline_strength = max(kalpa_params[2].w, 0.0);

    // Length-guarded view reference to keep uniform bindings consistent.
    let to_view = view.world_position - in.world_position.xyz;
    let _view_dist = max(length(to_view), 1e-5);

    var tex_color = vec4<f32>(1.0);
    var local_uv = vec2<f32>(0.5, 0.5);
@if(VERTEX_UVS_A) {
    local_uv = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let atlas_uv = (vec2<f32>(col, row) + local_uv) / vec2<f32>(cols, rows);
    tex_color = textureSample(tex0, sampler0, atlas_uv);
}

    let base = tex_color * tint;
    if (base.a < 0.1) {
        discard;
    }

    var rgb = mix(base.rgb, vec3<f32>(1.0, 1.0, 1.0), flash_amt);
    rgb = rgb * (1.0 + emissive_boost);

    if (scanline_strength > 0.0) {
        let wave = 0.5 + 0.5 * sin(local_uv.y * 96.0 + time * 6.0);
        let scan_mod = 1.0 - clamp(scanline_strength, 0.0, 1.0) * 0.35 * wave;
        rgb = rgb * scan_mod;
    }

    return vec4<f32>(rgb, base.a);
}
