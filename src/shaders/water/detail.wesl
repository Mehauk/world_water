import bevy_shader_kit::shaders::noise::value2d::value_noise_2d;

struct WaterDetail {
    drift: vec2<f32>,
    detail_scale: f32,
    flow_scale: f32,
    flow_speed: f32,
    flow_strength: f32,
    layer_ratio: f32,
    gradient_step: f32,
    blend_a: f32,
    blend_b: f32,
    normal_gain: f32,
    foam_gain: f32,
    pad0: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(105)
var<uniform> detail: WaterDetail;

fn detail_flow(p: vec2<f32>, time: f32) -> vec2<f32> {
    let t = time * detail.flow_speed;
    let q = p * detail.flow_scale;
    let u = value_noise_2d(q + vec2<f32>(t, -t * 0.6));
    let v = value_noise_2d(q * 1.7 - vec2<f32>(t * 0.8, t));
    return (vec2<f32>(u, v) - vec2<f32>(0.5)) * 2.0 * detail.flow_strength;
}

fn noise_gradient(p: vec2<f32>, step: f32) -> vec2<f32> {
    let h = max(step, 1.0e-3);
    let c = value_noise_2d(p);
    let dx = value_noise_2d(p + vec2<f32>(h, 0.0)) - c;
    let dz = value_noise_2d(p + vec2<f32>(0.0, h)) - c;
    return vec2<f32>(dx, dz) / h;
}

const DETAIL_FINE_WEIGHT: f32 = 0.055;
const DETAIL_FINE_TRAVEL: f32 = 2.6;
const DETAIL_FINE_FADE_NEAR: f32 = 15.0;
const DETAIL_FINE_FADE_FAR: f32 = 120.0;
const DETAIL_FINE_PIXELS: f32 = 2.0;
const DETAIL_FAST_FADE_NEAR: f32 = 70.0;
const DETAIL_FAST_FADE_FAR: f32 = 240.0;
const DETAIL_SLOW_FADE_NEAR: f32 = 70.0;
const DETAIL_SLOW_FADE_FAR: f32 = 260.0;
const DETAIL_SLOW_FAR_PLATEAU: f32 = 1.5;
const DETAIL_SLOW_RISE_NEAR: f32 = 260.0;
const DETAIL_SLOW_RISE_FAR: f32 = 420.0;
const DETAIL_SLOW_PIXELS: f32 = 2.0;

fn detail_slope(p: vec2<f32>, time: f32, distance: f32) -> vec2<f32> {
    let scrolled = p * detail.detail_scale + detail_flow(p, time);
    let travel = detail.drift * time;
    let ratio = max(detail.layer_ratio, 1.01);
    let finer = ratio * ratio;
    let footprint = max(length(fwidth(p)), 0.01);
    let slow_mult = min(1.0, 1.0 / max(footprint * DETAIL_SLOW_PIXELS * detail.detail_scale, 1.0e-4));
    let slow = noise_gradient((scrolled - travel * 2.0) * slow_mult, detail.gradient_step * slow_mult) * detail.blend_a * slow_mult;
    let fast = noise_gradient(scrolled * ratio + travel, detail.gradient_step / ratio) * detail.blend_b * ratio;
    let fine_freq = min(finer, 1.0 / max(footprint * DETAIL_FINE_PIXELS * detail.detail_scale, 1.0e-4));
    let fine = noise_gradient(scrolled * fine_freq - travel * DETAIL_FINE_TRAVEL, detail.gradient_step / fine_freq) * DETAIL_FINE_WEIGHT * fine_freq;
    let fast_fade = 1.0 - smoothstep(DETAIL_FAST_FADE_NEAR, DETAIL_FAST_FADE_FAR, distance);
    let fine_fade = 1.0 - smoothstep(DETAIL_FINE_FADE_NEAR, DETAIL_FINE_FADE_FAR, distance);
    let slow_fade = 1.0 - smoothstep(DETAIL_SLOW_FADE_NEAR, DETAIL_SLOW_FADE_FAR, distance) + DETAIL_SLOW_FAR_PLATEAU * smoothstep(DETAIL_SLOW_RISE_NEAR, DETAIL_SLOW_RISE_FAR, distance);
    return slow * slow_fade + fast * fast_fade + fine * fine_fade;
}

const DETAIL_FOAM_FLOOR: f32 = 0.85;
const DETAIL_FOAM_CEIL: f32 = 1.4;

fn detail_foam(slope: vec2<f32>) -> f32 {
    return smoothstep(DETAIL_FOAM_FLOOR, DETAIL_FOAM_CEIL, length(slope) * detail.foam_gain);
}

const DETAIL_GLINT_FREQ: f32 = 2.5;
const DETAIL_GLINT_STEP: f32 = 0.25;
const DETAIL_GLINT_TRAVEL: f32 = 1.7;
const DETAIL_GLINT_GAIN: f32 = 2.1;
const DETAIL_GLINT_FOOTPRINT: f32 = 2.0;

fn detail_glint_slope(p: vec2<f32>, time: f32, footprint: f32) -> vec2<f32> {
    let freq = min(DETAIL_GLINT_FREQ, 1.0 / max(footprint * DETAIL_GLINT_FOOTPRINT, 1.0e-3));
    let travel = detail.drift * time * DETAIL_GLINT_TRAVEL;
    return noise_gradient(p * freq + travel, DETAIL_GLINT_STEP) * DETAIL_GLINT_GAIN;
}
