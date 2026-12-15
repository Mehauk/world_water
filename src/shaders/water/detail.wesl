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

const DETAIL_FINE_WEIGHT: f32 = 0.045;
const DETAIL_FINE_TRAVEL: f32 = 2.6;
const DETAIL_FINE_FADE_NEAR: f32 = 15.0;
const DETAIL_FINE_FADE_FAR: f32 = 50.0;
const DETAIL_FAST_FADE_NEAR: f32 = 40.0;
const DETAIL_FAST_FADE_FAR: f32 = 120.0;
const DETAIL_SLOW_FADE_NEAR: f32 = 70.0;
const DETAIL_SLOW_FADE_FAR: f32 = 260.0;
const DETAIL_FLOW_LOOP: f32 = 16.0;
const DETAIL_FLOW_GAIN: f32 = 0.8;

fn detail_octaves(scrolled: vec2<f32>, travel: vec2<f32>, distance: f32) -> vec2<f32> {
    let ratio = max(detail.layer_ratio, 1.01);
    let finer = ratio * ratio;
    let slow = noise_gradient(scrolled - travel * 2.0, detail.gradient_step) * detail.blend_a;
    let fast = noise_gradient(scrolled * ratio + travel, detail.gradient_step / ratio) * detail.blend_b * ratio;
    let fine = noise_gradient(scrolled * finer - travel * DETAIL_FINE_TRAVEL, detail.gradient_step / finer) * DETAIL_FINE_WEIGHT * finer;
    let fast_fade = 1.0 - smoothstep(DETAIL_FAST_FADE_NEAR, DETAIL_FAST_FADE_FAR, distance);
    let fine_fade = 1.0 - smoothstep(DETAIL_FINE_FADE_NEAR, DETAIL_FINE_FADE_FAR, distance);
    let slow_fade = 1.0 - smoothstep(DETAIL_SLOW_FADE_NEAR, DETAIL_SLOW_FADE_FAR, distance);
    return slow * slow_fade + fast * fast_fade + fine * fine_fade;
}

fn detail_slope(p: vec2<f32>, time: f32, distance: f32, flow: vec2<f32>) -> vec2<f32> {
    let scrolled = p * detail.detail_scale + detail_flow(p, time);
    let speed = detail.drift + flow * detail.detail_scale * DETAIL_FLOW_GAIN;
    let cycle = time / DETAIL_FLOW_LOOP;
    let phase = abs(fract(cycle) * 2.0 - 1.0);
    let lead = detail_octaves(scrolled, speed * (fract(cycle + 0.5) * DETAIL_FLOW_LOOP), distance);
    let trail = detail_octaves(scrolled, speed * (fract(cycle) * DETAIL_FLOW_LOOP), distance);
    let energy = sqrt(phase * phase + (1.0 - phase) * (1.0 - phase));
    return mix(trail, lead, phase) / energy;
}

fn detail_foam(slope: vec2<f32>) -> f32 {
    return clamp(length(slope) * detail.foam_gain, 0.0, 1.0);
}
