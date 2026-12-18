import package::shaders::water::optics_types::WaterOptics;

struct WaterParams {
    time: f32,
    water_height: f32,
    foam_width: f32,
    foam_strength: f32,
    ripple_normal: f32,
    ripple_foam: f32,
    wave_energy: f32,
    refraction: f32,
    optics: WaterOptics,
    swell_edge_length: f32,
    reflection_sphere_on: f32,
    ocean_body: f32,
    ssr_steps: f32,
    reflection_sphere: vec4<f32>,
    body_follows_mesh: f32,
    chute_waves: f32,
    pad0: f32,
    pad1: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<uniform> water: WaterParams;

struct WaterContext {
    p: vec3<f32>,
    depth: f32,
    shore_edge: f32,
    crest_edge: f32,
    river_edge: f32,
    obstacle_edge: f32,
    advected_foam: f32,
    pattern: f32,
    foam: f32,
    veil: f32,
    ripple: vec2<f32>,
    detail: vec2<f32>,
    slope: vec2<f32>,
    blend: f32,
    tint: f32,
    fft_foam: f32,
}
