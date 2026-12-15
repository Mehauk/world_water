import bevy_shader_kit::shaders::noise::value2d::value_noise_2d;
import package::shaders::water::terrain::terrain_gradient_at;
import package::shaders::water::terrain::terrain_height_at;
import package::shaders::water::types::water;

const COAST_TAU: f32 = 6.28318530718;
const COAST_GRAVITY: f32 = 9.81;
const COAST_SLOPE_FLOOR: f32 = 0.08;
const COAST_SLOPE_CEILING: f32 = 1.0;
const COAST_SHORE_ZONE: f32 = 6.0;
const COAST_LAP_DEPTH: f32 = 0.35;
const COAST_SHOAL_DEPTH: f32 = 4.0;
const COAST_BREAK_DEPTH: f32 = 1.5;
const COAST_CREST_SKEW: f32 = 0.35;
const COAST_BREAK_GAIN: f32 = 1.6;
const COAST_SHOAL_FLOOR: f32 = 0.05;
const COAST_WOBBLE: vec2<f32> = vec2<f32>(0.31, 0.47);
const COAST_SWASH_WARP: f32 = 2.0;

struct WaterCoast {
    swash_amplitude: f32,
    swash_speed: f32,
    swash_wavelength: f32,
    swash_reach: f32,
    feather_depth: f32,
    foam_bands: f32,
    lap_scale: f32,
    pad0: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(120)
var<uniform> coast: WaterCoast;

struct CoastWave {
    slope: vec2<f32>,
    band: f32,
    phase: f32,
    skew: f32,
}

fn coast_reach() -> f32 {
    return max(coast.swash_reach, 0.05);
}

fn coast_wavelength() -> f32 {
    return max(coast.swash_wavelength, 0.5);
}

fn coast_cutoff_depth() -> f32 {
    return coast_wavelength() / COAST_TAU;
}

fn coast_wavenumber0() -> f32 {
    return COAST_TAU / coast_wavelength();
}

fn coast_omega() -> f32 {
    return coast_wavenumber0() * max(coast.swash_speed, 0.01);
}

fn coast_phase_speed(depth: f32) -> f32 {
    return sqrt(COAST_GRAVITY * min(max(depth, 0.0), coast_cutoff_depth()));
}

fn coast_wavenumber(depth: f32) -> f32 {
    let floor_depth = min(max(depth, 0.0), coast_cutoff_depth());
    let h = max(floor_depth, COAST_SHOAL_FLOOR);
    return coast_wavenumber0() * sqrt(coast_cutoff_depth() / h);
}

fn coast_shoal_phase(depth: f32, slope: f32) -> f32 {
    let cutoff = coast_cutoff_depth();
    let shoaled = clamp(depth, 0.0, cutoff);
    let deep = max(depth - cutoff, 0.0);
    return coast_wavenumber0() * (2.0 * sqrt(cutoff * shoaled) + deep) / slope;
}

fn coast_crest(phase: f32, skew: f32) -> f32 {
    return sin(phase) + skew * sin(2.0 * phase);
}

fn coast_crest_slope(phase: f32, skew: f32) -> f32 {
    return cos(phase) + 2.0 * skew * cos(2.0 * phase);
}

fn coast_vert_damp(rest_depth: f32) -> f32 {
    let deep = smoothstep(0.0, COAST_SHOAL_DEPTH, rest_depth);
    let shallow = mix(coast.lap_scale, 1.0, deep);
    return shallow * smoothstep(-coast_reach(), COAST_LAP_DEPTH, rest_depth);
}

fn coast_lap_band(rest_depth: f32) -> f32 {
    let in_land = smoothstep(-coast_reach(), 0.0, rest_depth);
    let off_sea = 1.0 - smoothstep(COAST_LAP_DEPTH, COAST_SHORE_ZONE, rest_depth);
    return in_land * off_sea;
}

fn coast_break_skew(rest_depth: f32) -> f32 {
    return COAST_CREST_SKEW * (1.0 - smoothstep(0.0, COAST_BREAK_DEPTH, rest_depth));
}

fn coast_wave(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    let grad = terrain_gradient_at(world_xz);
    let rise = max(length(grad), COAST_SLOPE_FLOOR);
    let slope = min(rise, COAST_SLOPE_CEILING);
    let depth = max(water.water_height - terrain_height_at(world_xz), 0.0);
    let wobble_arg = dot(world_xz, COAST_WOBBLE) + time * 0.13;
    let phase = coast_shoal_phase(depth, slope) + coast_omega() * time + 0.4 * sin(wobble_arg);
    let band = coast_lap_band(rest_depth);
    let skew = coast_break_skew(rest_depth);
    let onshore = -grad / rise;
    let dphase = coast_wavenumber(depth) * onshore + COAST_WOBBLE * 0.4 * cos(wobble_arg);
    let wave_slope = coast.swash_amplitude * band * coast_crest_slope(phase, skew) * dphase;
    return CoastWave(wave_slope, band, phase, skew);
}

fn coast_swash(wave: CoastWave) -> f32 {
    return coast.swash_amplitude * wave.band * coast_crest(wave.phase, wave.skew);
}

fn coast_surf_foam(wave: CoastWave, world_xz: vec2<f32>, pattern: f32) -> f32 {
    let streak = value_noise_2d(world_xz * 0.35) + value_noise_2d(world_xz * 1.1) * 0.5;
    let phase = wave.phase + (streak - 0.75) * COAST_SWASH_WARP;
    let shape = coast_crest(phase, wave.skew);
    let crest = pow(max(shape, 0.0), 6.0);
    let wash = pow(max(-shape, 0.0), 8.0) * 0.5;
    let bore = 1.0 + wave.skew * COAST_BREAK_GAIN;
    return clamp((crest + wash) * wave.band * (0.35 + 0.65 * pattern) * coast.foam_bands * bore, 0.0, 1.0);
}
