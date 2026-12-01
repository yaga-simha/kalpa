// ============================================================================
// Real-Time 4-Octave Gerstner Ocean Vertex Shader (`shaders/ocean_water_vert.wesl`)
// ============================================================================
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, wave_amp, wave_speed, choppiness)
//   - `kalpa_params[6]`: (ripple_x, ripple_z, ripple_radius, ripple_amp)

import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

fn eval_gerstner(
    xz: vec2<f32>,
    dir: vec2<f32>,
    wavelength: f32,
    amp: f32,
    steep: f32,
    t: f32,
    disp: ptr<function, vec3<f32>>,
    tangent: ptr<function, vec3<f32>>,
    binormal: ptr<function, vec3<f32>>,
) {
    let d = normalize(dir);
    let k = 6.2831853 / wavelength;
    let c = sqrt(9.8 / k);
    let f = k * (dot(d, xz) - c * t);
    let sf = sin(f);
    let cf = cos(f);
    let q = clamp(steep, 0.0, 0.55);

    (*disp).x += d.x * (q * amp * cf);
    (*disp).y += amp * sf;
    (*disp).z += d.y * (q * amp * cf);

    let wa = k * amp;
    (*tangent).x -= d.x * d.x * (q * wa * sf);
    (*tangent).y += d.x * (wa * cf);
    (*tangent).z -= d.x * d.y * (q * wa * sf);

    (*binormal).x -= d.x * d.y * (q * wa * sf);
    (*binormal).y += d.y * (wa * cf);
    (*binormal).z -= d.y * d.y * (q * wa * sf);
}

@vertex
fn vertex(vertex_no_morph: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let vertex = decompress_vertex(vertex_no_morph, vertex_no_morph.instance_index);
    let world_from_local = mesh_functions::get_world_from_local(vertex_no_morph.instance_index);

    let time = kalpa_params[0].x;
    let wave_amp = select(kalpa_params[0].y, 0.38, kalpa_params[0].y <= 0.0);
    let wave_speed = select(kalpa_params[0].z, 1.0, kalpa_params[0].z <= 0.0);
    let chop = select(kalpa_params[0].w, 0.36, kalpa_params[0].w <= 0.0);
    let t = time * wave_speed;

    let base_world = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    let xz = base_world.xz;

    // Gentle distance attenuation near outer horizon edges so waves blend seamlessly into the sky
    let dist_fade = 1.0 - smoothstep(42.0, 82.0, length(xz));
    let eff_amp = wave_amp * (0.25 + 0.75 * dist_fade);

    var disp = vec3<f32>(0.0);
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var binormal = vec3<f32>(0.0, 0.0, 1.0);

    eval_gerstner(xz, vec2<f32>(0.88, 0.47), 16.5, eff_amp * 0.52, chop, t, &disp, &tangent, &binormal);
    eval_gerstner(xz, vec2<f32>(-0.42, 0.91), 10.2, eff_amp * 0.28, chop * 0.9, t * 1.12, &disp, &tangent, &binormal);
    eval_gerstner(xz, vec2<f32>(0.26, -0.96), 6.4, eff_amp * 0.14, chop * 0.75, t * 1.28, &disp, &tangent, &binormal);
    eval_gerstner(xz, vec2<f32>(-0.85, -0.52), 3.7, eff_amp * 0.07, chop * 0.6, t * 1.45, &disp, &tangent, &binormal);

    // Interactive radial shockwave ripple from clicks / Space tsunami impulse
    let rip_center = kalpa_params[6].xy;
    let rip_radius = kalpa_params[6].z;
    let rip_amp = max(kalpa_params[6].w, 0.0);
    if rip_amp > 0.001 {
        let to_p = xz - rip_center;
        let r = max(length(to_p), 0.001);
        let delta = r - rip_radius;
        let env = exp(-delta * delta * 0.65) * rip_amp;
        let wave_h = cos(delta * 2.8) * env;
        disp.y += wave_h;
        let d_wave = (-2.8 * sin(delta * 2.8) - 1.3 * delta * cos(delta * 2.8)) * env;
        let rdir = to_p / r;
        tangent.y += d_wave * rdir.x;
        binormal.y += d_wave * rdir.y;
    }

    let displaced_world = vec4<f32>(base_world.xyz + disp, 1.0);
    let n = normalize(cross(binormal, tangent));

    out.world_position = displaced_world;
    out.position = position_world_to_clip(displaced_world.xyz);
    out.world_normal = n;

@if(VERTEX_UVS_A)
    out.uv = vertex.uv;
@if(VERTEX_UVS_B)
    out.uv_b = vertex.uv_b;
@if(VERTEX_TANGENTS)
    out.world_tangent = vec4<f32>(normalize(tangent), 1.0);
@if(VERTEX_COLORS)
    out.color = vertex.color;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex_no_morph.instance_index;

    return out;
}
