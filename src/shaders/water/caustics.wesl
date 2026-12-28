import bevy_shader_kit::shaders::noise::value2d::value_noise_2d;
import bevy_shader_kit::shaders::optics::refraction::snell_refract;
import package::shaders::water::caustics_core::caustic_pattern_at;
import package::shaders::water::optics_types::WaterOptics;

struct WaterCaustics {
    strength: f32,
    scale: f32,
    speed: f32,
    sharpness: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(107)
var<uniform> caustics: WaterCaustics;

const CAUSTIC_IOR: f32 = 1.333;
const CAUSTIC_CHROMATIC: f32 = 0.06;
const CAUSTIC_FOCUS_DEPTH: f32 = 0.35;
const CAUSTIC_SHADOW_LUMA: f32 = 0.15;
const CAUSTIC_OPAQUE_DEPTH: f32 = 25.0;

fn caustic_pattern(p: vec2<f32>, time: f32) -> f32 {
    return caustic_pattern_at(p, time, caustics.scale, caustics.speed, caustics.sharpness);
}

fn caustic_gain(pattern: f32, blend: f32) -> f32 {
    return pow(pattern, 1.5) * (1.0 - blend) * caustics.strength;
}

fn sun_underwater(optics: WaterOptics) -> vec3<f32> {
    return snell_refract(optics.sun_direction, vec3<f32>(0.0, 1.0, 0.0), 1.0 / CAUSTIC_IOR);
}

fn seabed_caustics(
    bed_xz: vec2<f32>,
    vertical_depth: f32,
    optical_depth: f32,
    seabed: vec3<f32>,
    time: f32,
    optics: WaterOptics,
) -> vec3<f32> {
    let extinction = optics.scattering + optics.absorption;
    if (caustics.strength <= 0.0 || vertical_depth <= 0.0) {
        return vec3<f32>(0.0);
    }
    if (dot(extinction, vec3<f32>(1.0)) / 3.0 * optical_depth >= CAUSTIC_OPAQUE_DEPTH) {
        return vec3<f32>(0.0);
    }
    let sun_under = sun_underwater(optics);
    let drift = sun_under.xz / max(-sun_under.y, 0.1);
    let base = bed_xz + drift * vertical_depth;
    let shift = drift * vertical_depth * CAUSTIC_CHROMATIC;
    let r = caustic_pattern_at(base + shift, time, caustics.scale, caustics.speed, caustics.sharpness);
    let g = caustic_pattern_at(base, time, caustics.scale, caustics.speed, caustics.sharpness);
    let b = caustic_pattern_at(base - shift, time, caustics.scale, caustics.speed, caustics.sharpness);
    let focus = smoothstep(0.0, CAUSTIC_FOCUS_DEPTH, vertical_depth) * exp(-extinction * optical_depth);
    let shadow = smoothstep(0.0, CAUSTIC_SHADOW_LUMA, dot(seabed, vec3<f32>(0.333)));
    let mottle = 0.15 + 1.7 * smoothstep(0.35, 0.8, value_noise_2d(base * 0.13 + vec2<f32>(time * 0.05, -time * 0.04)));
    return pow(vec3<f32>(r, g, b), vec3<f32>(1.5)) * focus * shadow * caustics.strength * mottle;
}
