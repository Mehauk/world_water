import bevy_shader_kit::shaders::noise::value2d::value_noise_2d;
import package::shaders::water::terrain::terrain_gradient_at;
import package::shaders::water::terrain::terrain_height_at;
import package::shaders::water::types::water;

const COAST_TAU: f32 = 6.28318530718;
const COAST_SLOPE_FLOOR: f32 = 0.08;
const COAST_SLOPE_CEILING: f32 = 1.0;
const COAST_SHORE_ZONE: f32 = 6.0;
const COAST_LAP_DEPTH: f32 = 0.35;
const COAST_SHOAL_DEPTH: f32 = 4.0;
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
}

fn coast_reach() -> f32 {
    return max(coast.swash_reach, 0.05);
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

fn coast_wave(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    let grad = terrain_gradient_at(world_xz);
    let rise = max(length(grad), COAST_SLOPE_FLOOR);
    let slope = min(rise, COAST_SLOPE_CEILING);
    let shore_coord = (water.water_height - terrain_height_at(world_xz)) / slope;
    let k = COAST_TAU / max(coast.swash_wavelength, 0.5);
    let wobble_arg = dot(world_xz, COAST_WOBBLE) + time * 0.13;
    let phase = k * (shore_coord + coast.swash_speed * time) + 0.4 * sin(wobble_arg);
    let band = coast_lap_band(rest_depth);
    let dphase = k * (-grad / rise) + COAST_WOBBLE * 0.4 * cos(wobble_arg);
    let wave_slope = coast.swash_amplitude * band * cos(phase) * dphase;
    return CoastWave(wave_slope, band, phase);
}

fn coast_swash(wave: CoastWave) -> f32 {
    return coast.swash_amplitude * wave.band * sin(wave.phase);
}

fn coast_surf_foam(wave: CoastWave, world_xz: vec2<f32>, pattern: f32) -> f32 {
    let streak = value_noise_2d(world_xz * 0.35) + value_noise_2d(world_xz * 1.1) * 0.5;
    let phase = wave.phase + (streak - 0.75) * COAST_SWASH_WARP;
    let crest = pow(max(sin(phase), 0.0), 6.0);
    let wash = pow(max(-sin(phase), 0.0), 8.0) * 0.5;
    return clamp((crest + wash) * wave.band * (0.35 + 0.65 * pattern) * coast.foam_bands, 0.0, 1.0);
}
