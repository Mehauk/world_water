const SWELL_TAU: f32 = 6.28318530718;
const SWELL_SHOAL_DEPTH: f32 = 4.0;
const CLIPMAP_RING_HALF_CELLS: f32 = 32.0;

struct SwellWave {
    direction: vec2<f32>,
    amplitude: f32,
    wavelength: f32,
    speed: f32,
    steepness: f32,
    pad0: f32,
    pad1: f32,
}

struct SwellSet {
    count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    waves: array<SwellWave, 4>,
}

fn shore_vert_damp(rest_depth: f32) -> f32 {
    return smoothstep(0.0, SWELL_SHOAL_DEPTH, rest_depth);
}

fn shore_horiz_damp(rest_depth: f32) -> f32 {
    return smoothstep(0.5, SWELL_SHOAL_DEPTH, rest_depth);
}

fn nyquist_wave_damp(wavelength: f32, edge_len: f32) -> f32 {
    if (edge_len <= 0.0) {
        return 1.0;
    }
    return smoothstep(2.0 * edge_len, 4.0 * edge_len, wavelength);
}

fn clipmap_edge_length(base_step: f32, world_xz: vec2<f32>, viewer_xz: vec2<f32>) -> f32 {
    if (base_step <= 0.0) {
        return 0.0;
    }
    let footprint = max(abs(world_xz.x - viewer_xz.x), abs(world_xz.y - viewer_xz.y));
    return max(footprint / CLIPMAP_RING_HALF_CELLS, base_step);
}

fn swell_phase(wave: SwellWave, p: vec2<f32>, time: f32) -> f32 {
    let k = SWELL_TAU / wave.wavelength;
    return k * (dot(wave.direction, p) - wave.speed * time);
}

fn swell_offset(swell_set: SwellSet, p: vec2<f32>, time: f32, edge_len: f32) -> vec3<f32> {
    var offset = vec3<f32>(0.0);
    let count = min(swell_set.count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let wave = swell_set.waves[i];
        let phase = swell_phase(wave, p, time);
        let s = sin(phase);
        let c = cos(phase);
        let amplitude = wave.amplitude * nyquist_wave_damp(wave.wavelength, edge_len);
        let horizontal = wave.steepness * amplitude * c;
        offset = offset + vec3<f32>(wave.direction.x * horizontal, amplitude * s, wave.direction.y * horizontal);
    }
    return offset;
}

fn swell_height(swell_set: SwellSet, p: vec2<f32>, time: f32, edge_len: f32) -> f32 {
    let drift = swell_offset(swell_set, p, time, edge_len);
    return swell_offset(swell_set, p - drift.xz, time, edge_len).y;
}

fn swell_normal(swell_set: SwellSet, p: vec2<f32>, time: f32, edge_len: f32) -> vec3<f32> {
    var tangent = vec3<f32>(1.0, 0.0, 0.0);
    var binormal = vec3<f32>(0.0, 0.0, 1.0);
    let count = min(swell_set.count, 4u);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let wave = swell_set.waves[i];
        let k = SWELL_TAU / wave.wavelength;
        let phase = swell_phase(wave, p, time);
        let s = sin(phase);
        let c = cos(phase);
        let slope = wave.amplitude * k * nyquist_wave_damp(wave.wavelength, edge_len);
        let steep = wave.steepness * slope;
        tangent.y = tangent.y + slope * wave.direction.x * c;
        binormal.y = binormal.y + slope * wave.direction.y * c;
        tangent.x = tangent.x - steep * wave.direction.x * wave.direction.x * s;
        tangent.z = tangent.z - steep * wave.direction.x * wave.direction.y * s;
        binormal.x = binormal.x - steep * wave.direction.x * wave.direction.y * s;
        binormal.z = binormal.z - steep * wave.direction.y * wave.direction.y * s;
    }
    return normalize(cross(binormal, tangent));
}

