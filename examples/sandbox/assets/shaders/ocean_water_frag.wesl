// ============================================================================
// Physically-Inspired Ocean Surface Fragment Shader (`shaders/ocean_water_frag.wesl`)
// ============================================================================
// Calibrated for Bevy 0.20.1 AgX HDR tonemapping:
//   - Rich deep sapphire/emerald marine water body (linear photographic exposure)
//   - 4-octave high-frequency animated micro-capillary ripples for crisp water facets
//   - Physical F0=0.02 Schlick Fresnel sky + horizon reflection
//   - Backlit emerald-turquoise subsurface scattering through elevated wave crests
//   - Blazing dual-lobe GGX liquid-gold sun glitter path
//   - Organic crest whitecaps & interactive bioluminescent shockwave ring
//
// `kalpa_params` slot convention:
//   - `kalpa_params[0]`: (time, wave_amp, wave_speed, choppiness)
//   - `kalpa_params[1]`: deep_color_rgba
//   - `kalpa_params[2]`: shallow_sss_color_rgba
//   - `kalpa_params[3]`: (sun_dir_x, sun_dir_y, sun_dir_z, sun_intensity)
//   - `kalpa_params[4]`: sky_zenith_rgba
//   - `kalpa_params[5]`: sky_horizon_rgba
//   - `kalpa_params[6]`: (ripple_x, ripple_z, ripple_radius, ripple_amp)

import bevy_pbr::render::forward_io::VertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> kalpa_params: array<vec4<f32>, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(101)
var tex0: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102)
var sampler0: sampler;

fn micro_ripple_normal(xz: vec2<f32>, t: f32) -> vec3<f32> {
    let p1 = xz * 1.35 + vec2<f32>(t * 0.65, -t * 0.42);
    let p2 = xz * 2.95 + vec2<f32>(-t * 0.88, t * 0.72);
    let p3 = xz * 6.40 + vec2<f32>(t * 1.25, t * 0.96);
    let p4 = xz * 12.2 + vec2<f32>(-t * 1.70, -t * 1.35);
    let dx = cos(p1.x + sin(p1.y * 0.85)) * 0.085
           + cos(p2.x * 1.15 - p2.y * 0.75) * 0.058
           + sin(p3.x + p3.y * 1.2) * 0.036
           + cos(p4.x * 0.9 - p4.y * 1.1) * 0.020;
    let dz = sin(p1.y + cos(p1.x * 0.9)) * 0.085
           + sin(p2.y * 1.2 + p2.x * 0.65) * 0.058
           + cos(p3.y - p3.x * 1.1) * 0.036
           + sin(p4.y * 1.1 + p4.x * 0.8) * 0.020;
    return normalize(vec3<f32>(-dx, 1.0, -dz));
}

fn ggx_spec(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(3.1415926 * d * d, 1e-4);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let time = kalpa_params[0].x;
    let wave_amp = select(kalpa_params[0].y, 0.36, kalpa_params[0].y <= 0.0);
    let wave_speed = select(kalpa_params[0].z, 1.0, kalpa_params[0].z <= 0.0);
    let t = time * wave_speed;

    let raw_deep = kalpa_params[1];
    let deep_col = select(raw_deep.rgb, vec3<f32>(0.002, 0.016, 0.042), dot(raw_deep, raw_deep) <= 0.0001);
    let raw_sss = kalpa_params[2];
    let sss_col = select(raw_sss.rgb, vec3<f32>(0.008, 0.14, 0.18), dot(raw_sss, raw_sss) <= 0.0001);

    let raw_sun = kalpa_params[3];
    let sun_len = length(raw_sun.xyz);
    let sun_dir = select(vec3<f32>(0.31, 0.11, -0.94), raw_sun.xyz / max(sun_len, 1e-4), sun_len > 0.01);
    let sun_strength = select(raw_sun.w, 3.2, raw_sun.w <= 0.0);

    let raw_zenith = kalpa_params[4];
    let sky_zenith = select(raw_zenith.rgb, vec3<f32>(0.025, 0.085, 0.24), dot(raw_zenith, raw_zenith) <= 0.0001);
    let raw_horizon = kalpa_params[5];
    let sky_horizon = select(raw_horizon.rgb, vec3<f32>(0.42, 0.22, 0.12), dot(raw_horizon, raw_horizon) <= 0.0001);

    let wp = in.world_position.xyz;
    let to_view = view.world_position - wp;
    let view_dist = max(length(to_view), 1e-4);
    let v = to_view / view_dist;

    // Combine macro Gerstner normal with sharp animated wind ripples
    let detail_fade = 1.0 - smoothstep(18.0, 110.0, view_dist);
    let macro_n = normalize(in.world_normal);
    let micro_n = micro_ripple_normal(wp.xz, t);
    let n = normalize(vec3<f32>(
        macro_n.x + micro_n.x * 0.72 * detail_fade,
        max(macro_n.y, 0.18),
        macro_n.z + micro_n.z * 0.72 * detail_fade,
    ));

    let ndotv = clamp(dot(n, v), 0.001, 1.0);
    let ndotl = clamp(dot(n, sun_dir), 0.0, 1.0);

    // Physical water Schlick Fresnel (F0 = 0.02), restrained at mid-angles so deep marine hues shine through
    let fresnel = clamp(0.02 + 0.88 * pow(1.0 - ndotv, 4.6), 0.02, 0.90);

    // Photographic linear-space sky reflection (scaled into display-referred HDR range)
    let r = reflect(-v, n);
    let r_elev = clamp(r.y, 0.0, 1.0);
    let sky_refl = mix(sky_horizon, sky_zenith, pow(r_elev, 0.45)) * 0.34;
    let r_sun = clamp(dot(r, sun_dir), 0.0, 1.0);
    let sun_warmth = mix(vec3<f32>(1.0, 0.46, 0.14), vec3<f32>(1.0, 0.94, 0.82), clamp(sun_dir.y * 3.0, 0.0, 1.0));
    let sky_glow = sky_refl + sun_warmth * pow(r_sun, 36.0) * 0.55 * sun_strength;

    // Backlit turquoise-emerald subsurface scattering through elevated wave crests
    let crest_h = clamp((wp.y + wave_amp * 0.35) / max(wave_amp * 1.4, 0.10), 0.0, 1.0);
    let back_scatter = pow(clamp(dot(v, -sun_dir + n * 0.50), 0.0, 1.0), 3.2);
    let sun_vis = smoothstep(-0.04, 0.10, sun_dir.y);
    let sss = sss_col * (0.18 + 0.82 * crest_h + 1.85 * back_scatter * crest_h) * (0.30 + 0.70 * sun_vis);

    // Rich marine water body with subtle wave trough darkening
    let trough_dark = mix(0.65, 1.15, crest_h);
    let water_body = deep_col * trough_dark * (0.55 + 0.45 * ndotl) + sss;

    // Dual-lobe GGX sun specular glitter: crisp sparkling diamond glints + warm golden sea-path
    let h = normalize(sun_dir + v);
    let ndoth = clamp(dot(n, h), 0.0, 1.0);
    let spec_tight = ggx_spec(ndoth, 0.032) * 0.38;
    let spec_broad = ggx_spec(ndoth, 0.135) * 0.095;
    let specular = sun_warmth * (spec_tight + spec_broad) * sun_strength * sun_vis * (0.35 + 0.65 * fresnel);

    // Organic lacy sea-foam on steep wave peaks
    let foam_noise = 0.5 + 0.5 * sin(wp.x * 3.2 + sin(wp.z * 2.5 + t * 1.5)) * cos(wp.z * 3.4 - t * 1.2);
    let crest_foam = smoothstep(0.66, 0.94, crest_h + (1.0 - n.y) * 2.2) * smoothstep(0.36, 0.80, foam_noise);
    let foam_col = mix(sky_horizon * 0.35 + vec3<f32>(0.24), vec3<f32>(0.78, 0.80, 0.82), 0.55);

    // Interactive shockwave bioluminescent ring
    let rip_center = kalpa_params[6].xy;
    let rip_radius = kalpa_params[6].z;
    let rip_amp = max(kalpa_params[6].w, 0.0);
    var rip_glow = vec3<f32>(0.0);
    if rip_amp > 0.001 {
        let d_rip = abs(length(wp.xz - rip_center) - rip_radius);
        let ring = exp(-d_rip * d_rip * 2.0) * rip_amp;
        rip_glow = vec3<f32>(0.08, 0.92, 1.0) * ring * 2.2;
    }

    var surface = mix(water_body, sky_glow, fresnel);
    surface += specular + rip_glow;
    surface = mix(surface, foam_col, clamp(crest_foam * 0.48 * detail_fade, 0.0, 0.68));

    // Distant horizon mist blend so the 540m ocean dissolves seamlessly into the physical sky
    let horizon_fog = smoothstep(105.0, 255.0, view_dist);
    let horizon_tint = mix(sky_horizon * 0.36, sky_zenith * 0.32, 0.18);
    let final_rgb = mix(surface, horizon_tint, horizon_fog * 0.82);

    return vec4<f32>(final_rgb, 1.0);
}
