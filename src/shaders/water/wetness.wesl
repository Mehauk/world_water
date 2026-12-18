import package::shaders::water::flood::flood_fade;

const WET_DARKEN: f32 = 0.44;
const WET_ROUGHNESS: f32 = 0.06;
const WET_REFLECTANCE: f32 = 0.65;

struct WetPbr {
    base_color: vec4<f32>,
    perceptual_roughness: f32,
    reflectance: vec3<f32>,
}

fn wetness_at(
    ground: f32,
    depth: f32,
    water_height: f32,
    wetness_height: f32,
    feather: f32,
) -> f32 {
    let level = max(water_height, wetness_height);
    let soaked = 1.0 - smoothstep(level, level + feather, ground);
    return clamp(max(soaked, flood_fade(depth)), 0.0, 1.0);
}

fn apply_wet_pbr(
    base_color: vec4<f32>,
    perceptual_roughness: f32,
    reflectance: vec3<f32>,
    wetness: f32,
) -> WetPbr {
    var wet: WetPbr;
    wet.base_color = vec4<f32>(
        base_color.rgb * mix(vec3<f32>(1.0), vec3<f32>(WET_DARKEN), wetness),
        base_color.a,
    );
    wet.perceptual_roughness = mix(perceptual_roughness, WET_ROUGHNESS, wetness);
    wet.reflectance = mix(reflectance, vec3<f32>(WET_REFLECTANCE), wetness);
    return wet;
}
