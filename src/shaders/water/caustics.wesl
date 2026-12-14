import package::shaders::water::caustics_core::caustic_pattern_at;

struct WaterCaustics {
    strength: f32,
    scale: f32,
    speed: f32,
    sharpness: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(107)
var<uniform> caustics: WaterCaustics;

fn caustic_pattern(p: vec2<f32>, time: f32) -> f32 {
    return caustic_pattern_at(p, time, caustics.scale, caustics.speed, caustics.sharpness);
}

fn caustic_gain(pattern: f32, blend: f32) -> f32 {
    return pow(pattern, 1.5) * (1.0 - blend) * caustics.strength;
}
