import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_rgba};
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
const COAST_CLIFF_STENCIL: f32 = 2.5;
const COAST_CLIFF_SLOPE_LOW: f32 = 0.45;
const COAST_CLIFF_SLOPE_HIGH: f32 = 0.90;
const COAST_CLIFF_DEPTH: f32 = 2.5;
const COAST_CLIFF_SURGE: f32 = 0.45;
const COAST_CLAPOTIS_GAIN: f32 = 0.7;
const COAST_CLAPOTIS_CHURN: f32 = 1.5;
const COAST_CLIFF_FOAM_SCALE: f32 = 0.6;
const COAST_CLIFF_FOAM_FLOOR: f32 = 0.25;
const COAST_CLIFF_FOAM_GAIN: f32 = 2.6;
const COAST_CLIFF_REACH: f32 = 16.0;
const COAST_CLAPOTIS_DECAY: f32 = 14.0;
const COAST_REFRACT_RANGE: f32 = 40.0;
const COAST_CREST_WINDOW_LO: f32 = 0.3;
const COAST_CREST_WINDOW_MID: f32 = 0.9;
const COAST_CREST_WINDOW_FALL: f32 = 1.8;
const COAST_CREST_WINDOW_HI: f32 = 3.0;
const COAST_WASH_WINDOW_LO: f32 = 0.35;
const COAST_WASH_WINDOW_HI: f32 = 1.2;

struct WaterCoast {
    swash_amplitude: f32,
    swash_speed: f32,
    swash_wavelength: f32,
    swash_reach: f32,
    feather_depth: f32,
    foam_bands: f32,
    lap_scale: f32,
    baked: f32,
    swell_dir: vec2<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(120)
var<uniform> coast: WaterCoast;

@group(constants::MATERIAL_BIND_GROUP) @binding(124)
var<uniform> coastal_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(125)
var coastal_map: texture_2d<f32>;

struct CoastWave {
    slope: vec2<f32>,
    band: f32,
    phase: f32,
    skew: f32,
    seaward: vec2<f32>,
    cliff: f32,
    impact: f32,
    clap: f32,
}

fn coast_no_wave() -> CoastWave {
    return CoastWave(
        vec2<f32>(0.0), 0.0, 0.0, 0.0, vec2<f32>(0.0), 0.0, 0.0, 0.0
    );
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

fn coast_face_gradient(world_xz: vec2<f32>) -> vec2<f32> {
    let dh = vec2<f32>(
        terrain_height_at(world_xz + vec2<f32>(COAST_CLIFF_STENCIL, 0.0))
            - terrain_height_at(world_xz - vec2<f32>(COAST_CLIFF_STENCIL, 0.0)),
        terrain_height_at(world_xz + vec2<f32>(0.0, COAST_CLIFF_STENCIL))
            - terrain_height_at(world_xz - vec2<f32>(0.0, COAST_CLIFF_STENCIL)),
    );
    return dh / (2.0 * COAST_CLIFF_STENCIL);
}

fn coast_cliff_face(face_grad: vec2<f32>, rest_depth: f32) -> f32 {
    let steep = smoothstep(COAST_CLIFF_SLOPE_LOW, COAST_CLIFF_SLOPE_HIGH, length(face_grad));
    let at_the_foot = 1.0 - smoothstep(COAST_CLIFF_DEPTH, 2.0 * COAST_CLIFF_DEPTH, rest_depth);
    return steep * at_the_foot;
}

fn coast_face_landward(face_grad: vec2<f32>) -> vec2<f32> {
    let rise = length(face_grad);
    if (rise <= 0.0001) {
        return vec2<f32>(0.0);
    }
    return face_grad / rise;
}

fn coast_cliff_impact(cliff: f32, landward: vec2<f32>) -> f32 {
    return cliff * max(dot(coast.swell_dir, landward), 0.0);
}

fn coast_reflected_travel(seaward: vec2<f32>) -> vec2<f32> {
    return coast.swell_dir - 2.0 * dot(coast.swell_dir, seaward) * seaward;
}

fn coast_clapotis(world_xz: vec2<f32>, time: f32, depth: f32, travel: vec2<f32>) -> vec3<f32> {
    let k = coast_wavenumber(depth);
    let phase = k * dot(world_xz, travel) - coast_omega() * time;
    return vec3<f32>(-k * travel.x * cos(phase), -sin(phase), -k * travel.y * cos(phase));
}

fn coast_surge(damp: f32, wave: CoastWave) -> f32 {
    return mix(damp, 1.0 + COAST_CLIFF_SURGE * wave.impact, wave.cliff);
}

fn coast_cliff_foam(wave: CoastWave, world_xz: vec2<f32>) -> f32 {
    let churn = pow(max(wave.clap, 0.0), COAST_CLAPOTIS_CHURN);
    let lace = mix(COAST_CLIFF_FOAM_FLOOR, 1.0, value_noise_2d(world_xz * COAST_CLIFF_FOAM_SCALE));
    return clamp(
        wave.impact * churn * lace * COAST_CLIFF_FOAM_GAIN * coast.foam_bands,
        0.0,
        1.0,
    );
}

fn coast_lap_band(rest_depth: f32) -> f32 {
    let in_land = smoothstep(-coast_reach(), 0.0, rest_depth);
    let off_sea = 1.0 - smoothstep(COAST_LAP_DEPTH, COAST_SHORE_ZONE, rest_depth);
    return in_land * off_sea;
}

fn coast_break_skew(rest_depth: f32) -> f32 {
    return COAST_CREST_SKEW * (1.0 - smoothstep(0.0, COAST_BREAK_DEPTH, rest_depth));
}

fn coast_wave_legacy(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    let grad = terrain_gradient_at(world_xz);
    let rise = max(length(grad), COAST_SLOPE_FLOOR);
    let slope = min(rise, COAST_SLOPE_CEILING);
    let depth = max(water.water_height - terrain_height_at(world_xz), 0.0);
    let wobble_arg = dot(world_xz, COAST_WOBBLE) + time * 0.13;
    let phase = coast_shoal_phase(depth, slope) + coast_omega() * time + 0.4 * sin(wobble_arg);
    let band = coast_lap_band(rest_depth);
    let skew = coast_break_skew(rest_depth);
    let seaward = -grad / rise;
    let dphase = coast_wavenumber(depth) * seaward + COAST_WOBBLE * 0.4 * cos(wobble_arg);
    let face_grad = coast_face_gradient(world_xz);
    let cliff = coast_cliff_face(face_grad, rest_depth);
    let landward = coast_face_landward(face_grad);
    let impact = coast_cliff_impact(cliff, landward);
    let clap = coast_clapotis(world_xz, time, depth, coast_reflected_travel(-landward));
    let swell_surge = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * impact;
    let lap_slope = coast.swash_amplitude * band * coast_crest_slope(phase, skew) * dphase;
    let wave_slope = lap_slope + swell_surge * clap.xz;
    return CoastWave(wave_slope, band, phase, skew, seaward, cliff, impact, clap.y);
}

fn coast_wave_baked(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    let packed = field2d_sample_rgba(coastal_map, coastal_field, world_xz);
    let sdf = packed.x;
    let cliff = packed.y * exp(-max(sdf, 0.0) / COAST_CLIFF_REACH);
    let normal = vec2<f32>(cos(packed.z), sin(packed.z));
    let exposure = packed.w;
    let depth = max(water.water_height - terrain_height_at(world_xz), 0.0);
    let slope = min(max(depth / max(sdf, 0.5), COAST_SLOPE_FLOOR), COAST_SLOPE_CEILING);
    var travel = mix(coast.swell_dir, -normal, 1.0 - smoothstep(0.0, COAST_REFRACT_RANGE, sdf));
    if (length(travel) < 0.001) {
        travel = coast.swell_dir;
    }
    travel = normalize(travel);
    let wobble_arg = dot(world_xz, COAST_WOBBLE) + time * 0.13;
    let phase = coast_shoal_phase(depth, slope) + coast_omega() * time + 0.4 * sin(wobble_arg);
    let band = coast_lap_band(rest_depth) * (1.0 - cliff);
    let skew = coast_break_skew(rest_depth);
    let dphase = coast_wavenumber(depth) * travel + COAST_WOBBLE * 0.4 * cos(wobble_arg);
    let impact = exposure * cliff * clamp(dot(coast.swell_dir, -normal), 0.1, 1.0);
    let decay = exp(-max(sdf, 0.0) / COAST_CLAPOTIS_DECAY);
    let reflected = reflect(coast.swell_dir, normal);
    let clap = (coast_clapotis(world_xz, time, depth, travel) + coast_clapotis(world_xz, time, depth, reflected)) * decay;
    let surge = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * impact;
    let lap_slope = coast.swash_amplitude * exposure * band * coast_crest_slope(phase, skew) * dphase;
    let wave_slope = lap_slope + surge * clap.xz;
    return CoastWave(wave_slope, band, phase, skew, travel, cliff, impact, clap.y);
}

fn coast_wave(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    if (coast.baked > 0.5) {
        return coast_wave_baked(world_xz, time, rest_depth);
    }
    return coast_wave_legacy(world_xz, time, rest_depth);
}

fn coast_swash(wave: CoastWave) -> f32 {
    let lap = coast.swash_amplitude * wave.band * coast_crest(wave.phase, wave.skew);
    let standing = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * wave.impact * wave.clap;
    return lap + standing;
}

fn coast_surf_foam(wave: CoastWave, world_xz: vec2<f32>, pattern: f32, rest_depth: f32) -> f32 {
    let streak = value_noise_2d(world_xz * 0.35) + value_noise_2d(world_xz * 1.1) * 0.5;
    let phase = wave.phase + (streak - 0.75) * COAST_SWASH_WARP;
    let shape = coast_crest(phase, wave.skew);
    let crest_window =
        smoothstep(COAST_CREST_WINDOW_LO, COAST_CREST_WINDOW_MID, rest_depth)
        * (1.0 - smoothstep(COAST_CREST_WINDOW_FALL, COAST_CREST_WINDOW_HI, rest_depth));
    let wash_window = 1.0 - smoothstep(COAST_WASH_WINDOW_LO, COAST_WASH_WINDOW_HI, rest_depth);
    let crest = pow(max(shape, 0.0), 6.0) * crest_window;
    let wash = pow(max(-shape, 0.0), 8.0) * 0.5 * wash_window;
    let bore = 1.0 + wave.skew * COAST_BREAK_GAIN;
    return clamp((crest + wash) * wave.band * (0.35 + 0.65 * pattern) * coast.foam_bands * bore, 0.0, 1.0);
}
