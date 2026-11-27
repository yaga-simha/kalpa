import bevy_pbr::forward_io::VertexOutput;
import bevy_pbr::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let density = select(kalpa_params[0].y, 48.0, kalpa_params[0].y <= 0.0);
    let intensity = select(kalpa_params[0].z, 1.8, kalpa_params[0].z <= 0.0);
    let raw_tint = kalpa_params[1];
    let tint = select(raw_tint, vec4<f32>(0.15, 0.85, 1.0, 0.85), dot(raw_tint, raw_tint) <= 0.0001);

    let n = in.world_normal / max(length(in.world_normal), 1e-5);
    let to_view = view.world_position - in.world_position.xyz;
    let v = to_view / max(length(to_view), 1e-5);
    let fresnel = pow(1.0 - clamp(abs(dot(n, v)), 0.0, 1.0), 2.5);

    let wave = sin(in.world_position.y * density - time * 6.0);
    let scanlines = 0.65 + 0.35 * smoothstep(-0.3, 0.7, wave);
    let sweep = 0.85 + 0.15 * sin(in.world_position.y * 3.0 - time * 2.2);
    let pulse = 0.88 + 0.12 * sin(time * 3.5);

    var tex_mod = vec4<f32>(1.0);
@if(VERTEX_UVS_A) {
    tex_mod = textureSample(tex0, sampler0, in.uv);
}

    let glow = (0.22 + 1.35 * fresnel) * scanlines * sweep * pulse * intensity;
    let rgb = tint.rgb * tex_mod.rgb * glow;
    let alpha = clamp(tint.a * tex_mod.a * (0.3 + 0.7 * fresnel) * scanlines, 0.0, 1.0);
    return vec4<f32>(rgb, alpha);
}
