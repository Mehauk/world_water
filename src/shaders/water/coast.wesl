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
const COAST_BACKWASH_DEPTH: f32 = 1.2;
const COAST_BORE_SHARPNESS: f32 = 1.4;
const COAST_BACKWASH_GAIN: f32 = 0.35;
const COAST_BACKWASH_LAG: f32 = 0.6;
const COAST_RIB_SCALE: f32 = 0.06;
const COAST_RIB_STRETCH: f32 = 0.4;
const COAST_RIB_FLOOR: f32 = 0.25;
const COAST_RUNUP_SLOPE_PEAK: f32 = 0.8;
const COAST_BACKWASH_FOAM_GAIN: f32 = 1.4;
const COAST_BORE_FRONT_GAIN: f32 = 1.0;
const COAST_BORE_FRONT_SHARP: f32 = 2.0;
const COAST_CLIFF_STENCIL: f32 = 2.5;
const COAST_CLIFF_SLOPE_LOW: f32 = 0.45;
const COAST_CLIFF_SLOPE_HIGH: f32 = 0.90;
const COAST_CLIFF_DEPTH: f32 = 2.5;
const COAST_CLIFF_SURGE: f32 = 0.45;
const COAST_CLAPOTIS_GAIN: f32 = 0.7;
const COAST_CLAPOTIS_CHURN: f32 = 1.5;
const COAST_CLIFF_FOAM_SCALE: f32 = 0.6;
const COAST_CLIFF_FOAM_GAIN: f32 = 2.6;

struct WaterCoast {
    swash_amplitude: f32,
    swash_speed: f32,
    swash_wavelength: f32,
    swash_reach: f32,
    feather_depth: f32,
    foam_bands: f32,
    lap_scale: f32,
    pad0: f32,
    swell_dir: vec2<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(120)
var<uniform> coast: WaterCoast;

struct CoastWave {
    slope: vec2<f32>,
    band: f32,
    phase: f32,
    skew: f32,
    gate: f32,
    seaward: vec2<f32>,
    cliff: f32,
    impact: f32,
    clap: f32,
}

fn coast_no_wave() -> CoastWave {
    return CoastWave(
        vec2<f32>(0.0), 0.0, 0.0, 0.0, 0.0, vec2<f32>(0.0), 0.0, 0.0, 0.0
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

fn coast_backwash_gate(rest_depth: f32) -> f32 {
    return 1.0 - smoothstep(0.0, COAST_BACKWASH_DEPTH, rest_depth);
}

fn coast_bore(phase: f32) -> f32 {
    return pow(max(sin(phase), 0.0), COAST_BORE_SHARPNESS);
}

fn coast_bore_slope(phase: f32) -> f32 {
    let rising = max(sin(phase), 0.0);
    return COAST_BORE_SHARPNESS * pow(rising, COAST_BORE_SHARPNESS - 1.0) * cos(phase);
}

fn coast_drawdown(phase: f32) -> f32 {
    return -COAST_BACKWASH_GAIN * sin(phase - COAST_BACKWASH_LAG);
}

fn coast_drawdown_slope(phase: f32) -> f32 {
    return -COAST_BACKWASH_GAIN * cos(phase - COAST_BACKWASH_LAG);
}

fn coast_runup(phase: f32, skew: f32, gate: f32) -> f32 {
    let lap = coast_crest(phase, skew);
    return mix(lap, coast_bore(phase) + coast_drawdown(phase), gate);
}

fn coast_runup_slope(phase: f32, skew: f32, gate: f32) -> f32 {
    let lap = coast_crest_slope(phase, skew);
    return mix(lap, coast_bore_slope(phase) + coast_drawdown_slope(phase), gate);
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
    let lace = mix(COAST_RIB_FLOOR, 1.0, value_noise_2d(world_xz * COAST_CLIFF_FOAM_SCALE));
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

fn coast_wave(world_xz: vec2<f32>, time: f32, rest_depth: f32) -> CoastWave {
    let grad = terrain_gradient_at(world_xz);
    let rise = max(length(grad), COAST_SLOPE_FLOOR);
    let slope = min(rise, COAST_SLOPE_CEILING);
    let depth = max(water.water_height - terrain_height_at(world_xz), 0.0);
    let wobble_arg = dot(world_xz, COAST_WOBBLE) + time * 0.13;
    let phase = coast_shoal_phase(depth, slope) + coast_omega() * time + 0.4 * sin(wobble_arg);
    let band = coast_lap_band(rest_depth);
    let skew = coast_break_skew(rest_depth);
    let gate = coast_backwash_gate(rest_depth);
    let seaward = -grad / rise;
    let dphase = coast_wavenumber(depth) * seaward + COAST_WOBBLE * 0.4 * cos(wobble_arg);
    let face_grad = coast_face_gradient(world_xz);
    let cliff = coast_cliff_face(face_grad, rest_depth);
    let landward = coast_face_landward(face_grad);
    let impact = coast_cliff_impact(cliff, landward);
    let clap = coast_clapotis(world_xz, time, depth, coast_reflected_travel(-landward));
    let swell_surge = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * impact;
    let lap_slope = coast.swash_amplitude * band * coast_runup_slope(phase, skew, gate) * dphase;
    let wave_slope = lap_slope + swell_surge * clap.xz;
    return CoastWave(wave_slope, band, phase, skew, gate, seaward, cliff, impact, clap.y);
}

fn coast_swash(wave: CoastWave) -> f32 {
    let lap = coast.swash_amplitude * wave.band * coast_runup(wave.phase, wave.skew, wave.gate);
    let standing = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * wave.impact * wave.clap;
    return lap + standing;
}

fn coast_backwash_foam(wave: CoastWave, world_xz: vec2<f32>) -> f32 {
    let along = dot(world_xz, wave.seaward);
    let across = dot(world_xz, vec2<f32>(-wave.seaward.y, wave.seaward.x));
    let rib = value_noise_2d(vec2<f32>(across * COAST_RIB_STRETCH, along * COAST_RIB_SCALE));
    let rate = coast_runup_slope(wave.phase, wave.skew, wave.gate) / COAST_RUNUP_SLOPE_PEAK;
    let draining = pow(max(-rate, 0.0), 1.5);
    let bore_front = pow(max(rate, 0.0), COAST_BORE_FRONT_SHARP);
    let ribs = mix(COAST_RIB_FLOOR, 1.0, rib);
    let foam = draining * COAST_BACKWASH_FOAM_GAIN * ribs + bore_front * COAST_BORE_FRONT_GAIN;
    return clamp(foam * wave.band * wave.gate * coast.foam_bands, 0.0, 1.0);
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
