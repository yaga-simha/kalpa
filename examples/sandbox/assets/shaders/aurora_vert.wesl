// ============================================================================
// Volumetric Undulating Aurora Curtain Vertex Shader (`shaders/aurora_vert.wesl`)
// ============================================================================
// `kalpa_params[0]`: (time, wave_amp, intensity, freq)

import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};
import bevy_pbr::render::mesh_functions;
import bevy_pbr::render::view_transformations::position_world_to_clip;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@vertex
fn vertex(vertex_no_morph: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let vertex = decompress_vertex(vertex_no_morph, vertex_no_morph.instance_index);
    let world_from_local = mesh_functions::get_world_from_local(vertex_no_morph.instance_index);

    let time = kalpa_params[0].x;
    let amp = select(kalpa_params[0].y, 2.2, kalpa_params[0].y <= 0.0);
    let freq = select(kalpa_params[0].w, 0.16, kalpa_params[0].w <= 0.0);

    var wp = mesh_functions::mesh_position_local_to_world(
        world_from_local,
        vec4<f32>(vertex.position, 1.0),
    );
    let sway1 = sin(wp.x * freq + time * 0.55) * amp;
    let sway2 = cos(wp.x * freq * 1.9 - time * 0.38) * (amp * 0.45);
    wp.z += sway1 + sway2;
    wp.y += sin(wp.x * freq * 0.7 + time * 0.3) * (amp * 0.35);

    out.world_position = wp;
    out.position = position_world_to_clip(wp.xyz);
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex_no_morph.instance_index,
    );

@if(VERTEX_UVS_A)
    out.uv = vertex.uv;
@if(VERTEX_UVS_B)
    out.uv_b = vertex.uv_b;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex_no_morph.instance_index;

    return out;
}
