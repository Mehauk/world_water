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
    lean_gain: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(105)
var<uniform> detail: WaterDetail;

const DETAIL_SQRT3: f32 = 1.7320508;
const DETAIL_TAU: f32 = 6.28318530718;
const DETAIL_HEX_RADIUS: f32 = 9.0;
const DETAIL_SEED: u32 = 0x5EED157Bu;
const DETAIL_FINE_WEIGHT: f32 = 0.045;
const DETAIL_FINE_TRAVEL: f32 = 2.6;
const DETAIL_FLOW_LOOP: f32 = 16.0;
const DETAIL_FLOW_GAIN: f32 = 0.8;
const DETAIL_LEAN_STRETCH: f32 = 0.35;
const DETAIL_RESOLVE_NEAR: f32 = 0.5;
const DETAIL_RESOLVE_FAR: f32 = 3.0;
const DETAIL_FACING_FLOOR: f32 = 0.02;
const DETAIL_FLOW_ALIGN: f32 = 0.6;

struct DetailField {
    slope: vec2<f32>,
    cov: vec3<f32>,
}

struct DetailCell {
    c0: vec2<i32>,
    c1: vec2<i32>,
    c2: vec2<i32>,
    w0: f32,
    w1: f32,
    w2: f32,
}

fn detail_flow(p: vec2<f32>, time: f32) -> vec2<f32> {
    let t = time * detail.flow_speed;
    let q = p * detail.flow_scale;
    let u = value_noise_2d(q + vec2<f32>(t, -t * 0.6));
    let v = value_noise_2d(q * 1.7 - vec2<f32>(t * 0.8, t));
    return (vec2<f32>(u, v) - vec2<f32>(0.5)) * 2.0 * detail.flow_strength;
}

fn detail_smooth(b: f32) -> f32 {
    return b * b * (3.0 - 2.0 * b);
}

fn detail_lattice(p: vec2<f32>) -> DetailCell {
    let a = DETAIL_SQRT3 * DETAIL_HEX_RADIUS;
    let u = (p.x - p.y / DETAIL_SQRT3) / a;
    let v = (2.0 * p.y) / (DETAIL_SQRT3 * a);
    let i = floor(u);
    let j = floor(v);
    let fx = u - i;
    let fy = v - j;
    var cell: DetailCell;
    var b0: f32;
    var b1: f32;
    var b2: f32;
    if (fx + fy <= 1.0) {
        cell.c0 = vec2<i32>(i32(i), i32(j));
        cell.c1 = vec2<i32>(i32(i) + 1, i32(j));
        cell.c2 = vec2<i32>(i32(i), i32(j) + 1);
        b0 = 1.0 - fx - fy;
        b1 = fx;
        b2 = fy;
    } else {
        cell.c0 = vec2<i32>(i32(i) + 1, i32(j));
        cell.c1 = vec2<i32>(i32(i), i32(j) + 1);
        cell.c2 = vec2<i32>(i32(i) + 1, i32(j) + 1);
        b0 = fx + fy - 1.0;
        b1 = 1.0 - fx;
        b2 = 1.0 - fy;
    }
    let s0 = detail_smooth(b0);
    let s1 = detail_smooth(b1);
    let s2 = detail_smooth(b2);
    let norm = max(sqrt(s0 * s0 + s1 * s1 + s2 * s2), 1.0e-6);
    cell.w0 = s0 / norm;
    cell.w1 = s1 / norm;
    cell.w2 = s2 / norm;
    return cell;
}

fn detail_center(corner: vec2<i32>) -> vec2<f32> {
    let a = DETAIL_SQRT3 * DETAIL_HEX_RADIUS;
    return vec2<f32>(
        a * (f32(corner.x) + 0.5 * f32(corner.y)),
        f32(corner.y) * 1.5 * DETAIL_HEX_RADIUS,
    );
}

fn detail_tile_frame(corner: vec2<i32>, align: vec2<f32>) -> vec4<f32> {
    var h = (bitcast<u32>(corner.x) * 0x9E3779B1u)
        ^ (bitcast<u32>(corner.y) * 0x85EBCA77u)
        ^ (DETAIL_SEED * 0x27220A95u);
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h ^ (h >> 13u);
    let jitter = f32(h % 1013u) / 1013.0 * DETAIL_TAU;
    let theta = mix(jitter, atan2(align.y, align.x), DETAIL_FLOW_ALIGN);
    return vec4<f32>(
        cos(theta),
        sin(theta),
        f32((h >> 13u) % 1024u) / 1024.0,
        f32((h >> 23u) % 1024u) / 1024.0,
    );
}

fn detail_hex_height(p: vec2<f32>, freq: f32, align: vec2<f32>) -> f32 {
    let cell = detail_lattice(p);
    let corners = array<vec2<i32>, 3>(cell.c0, cell.c1, cell.c2);
    let weights = array<f32, 3>(cell.w0, cell.w1, cell.w2);
    var sum: f32 = 0.0;
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let frame = detail_tile_frame(corners[k], align);
        let offset = p - detail_center(corners[k]);
        let local = vec2<f32>(
            frame.x * offset.x + frame.y * offset.y,
            -frame.y * offset.x + frame.x * offset.y,
        ) * freq + frame.zw * 64.0;
        sum = sum + weights[k] * value_noise_2d(local);
    }
    return sum;
}

fn detail_hex_slope(p: vec2<f32>, freq: f32, step: f32, align: vec2<f32>) -> vec2<f32> {
    let h = max(step, 1.0e-3);
    let c = detail_hex_height(p, freq, align);
    return vec2<f32>(
        detail_hex_height(p + vec2<f32>(h, 0.0), freq, align) - c,
        detail_hex_height(p + vec2<f32>(0.0, h), freq, align) - c,
    ) / h;
}

fn noise_gradient(p: vec2<f32>, step: f32) -> vec2<f32> {
    let h = max(step, 1.0e-3);
    let c = value_noise_2d(p);
    let dx = value_noise_2d(p + vec2<f32>(h, 0.0)) - c;
    let dz = value_noise_2d(p + vec2<f32>(0.0, h)) - c;
    return vec2<f32>(dx, dz) / h;
}

fn detail_resolved(wavelength: f32, footprint: f32) -> f32 {
    return smoothstep(footprint * DETAIL_RESOLVE_NEAR, footprint * DETAIL_RESOLVE_FAR, wavelength);
}

fn detail_footprint(world: vec3<f32>, normal: vec3<f32>, eye: vec3<f32>, focal_px: f32) -> f32 {
    let to_eye = eye - world;
    let distance = max(length(to_eye), 1.0e-2);
    let facing = max(abs(dot(normal, to_eye / distance)), DETAIL_FACING_FLOOR);
    return max(distance / (focal_px * sqrt(facing)), 1.0e-3);
}

fn detail_covariance(variance: f32, flow: vec2<f32>) -> vec3<f32> {
    let speed = length(flow);
    var along = vec2<f32>(1.0, 0.0);
    if (speed > 1.0e-4) {
        along = flow / speed;
    }
    let across = vec2<f32>(-along.y, along.x);
    let spread = max(variance, 0.0) * 0.5;
    let strong = along * along * (1.0 + DETAIL_LEAN_STRETCH);
    let weak = across * across * (1.0 - DETAIL_LEAN_STRETCH);
    return vec3<f32>(
        spread * (strong.x + weak.x),
        spread * (strong.y + weak.y),
        spread * (along.x * along.y * (1.0 + DETAIL_LEAN_STRETCH)
            + across.x * across.y * (1.0 - DETAIL_LEAN_STRETCH)),
    );
}

fn detail_field(p: vec2<f32>, time: f32, footprint: f32, flow: vec2<f32>) -> DetailField {
    let scrolled = p * detail.detail_scale + detail_flow(p, time);
    let speed = detail.drift + flow * detail.detail_scale * DETAIL_FLOW_GAIN;
    let cycle = time / DETAIL_FLOW_LOOP;
    let phase = abs(fract(cycle) * 2.0 - 1.0);
    let lead = speed * (fract(cycle + 0.5) * DETAIL_FLOW_LOOP);
    let trail = speed * (fract(cycle) * DETAIL_FLOW_LOOP);
    let travel = mix(trail, lead, phase);
    let energy = sqrt(phase * phase + (1.0 - phase) * (1.0 - phase));
    let ratio = max(detail.layer_ratio, 1.01);
    let finer = ratio * ratio;

    let slow_wavelength = 1.0 / max(detail.detail_scale, 1.0e-3);
    let fast_wavelength = slow_wavelength / ratio;
    let fine_wavelength = slow_wavelength / finer;
    let slow_kept = detail_resolved(slow_wavelength, footprint);
    let fast_kept = detail_resolved(fast_wavelength, footprint);
    let fine_kept = detail_resolved(fine_wavelength, footprint);

    let slow = detail_hex_slope(scrolled - travel * 2.0, 1.0, detail.gradient_step, speed) * detail.blend_a;
    let fast = noise_gradient(scrolled * ratio + travel, detail.gradient_step / ratio) * detail.blend_b * ratio;
    let fine = noise_gradient(scrolled * finer - travel * DETAIL_FINE_TRAVEL, detail.gradient_step / finer) * DETAIL_FINE_WEIGHT * finer;

    let slope = (slow * slow_kept + fast * fast_kept + fine * fine_kept) / max(energy, 1.0e-3);
    let lean_scale = detail.normal_gain / max(energy, 1.0e-3);
    var cov = detail_covariance(dot(slow, slow) * (1.0 - slow_kept) * lean_scale * lean_scale, flow);
    cov = cov + detail_covariance(dot(fast, fast) * (1.0 - fast_kept) * lean_scale * lean_scale, flow);
    cov = cov + detail_covariance(dot(fine, fine) * (1.0 - fine_kept) * lean_scale * lean_scale, flow);
    return DetailField(slope, cov);
}

fn detail_foam(slope: vec2<f32>) -> f32 {
    return clamp(length(slope) * detail.foam_gain, 0.0, 1.0);
}
