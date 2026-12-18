import bevy_shader_kit::shaders::noise::cellular2d::cellular_seams_2d;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;
import package::shaders::water::dye::dye;
import package::shaders::water::optics_types::WaterOptics;

const FOAM_WEB_WARP: f32 = 0.7;
const FOAM_WEB_LACE: f32 = 0.5;
const FOAM_WEB_WEB: f32 = 3.1;
const FOAM_WEB_WEB_SEAM: f32 = 0.45;
const FOAM_WEB_BUBBLE: f32 = 9.0;
const FOAM_WEB_BUBBLE_SEAM: f32 = 0.5;
const FOAM_FROTH_SCALE: f32 = 0.6;
const FOAM_FROTH_TRAIL: f32 = 0.35;
const FOAM_FROTH_WEIGHT: f32 = 0.55;
const FOAM_LACE_WEIGHT: f32 = 0.75;
const FOAM_LACE_CELL: f32 = 3.1;
const FOAM_LACE_FLOW_MIN: f32 = 0.35;
const FOAM_LACE_STRETCH_ALONG: f32 = 0.45;
const FOAM_LACE_STRETCH_ACROSS: f32 = 1.4;
const FOAM_DENSITY: f32 = 3.0;
const FOAM_OPAQUE: f32 = 0.85;
const FOAM_ROUGHNESS: f32 = 0.85;
const FOAM_PATTERN_FLOOR: f32 = 0.45;
const FOAM_PATTERN_CEIL: f32 = 0.85;
const FOAM_CREST_TILT_FLOOR: f32 = 0.28;
const FOAM_CREST_TILT_CEIL: f32 = 0.55;
const FOAM_RIVER_SPEED_FLOOR: f32 = 0.6;
const FOAM_RIVER_SPEED_CEIL: f32 = 2.5;
const FOAM_SEA_DRIFT: vec2<f32> = vec2<f32>(0.05, -0.035);
const FOAM_BUBBLE_FADE_NEAR: f32 = 6.0;
const FOAM_BUBBLE_FADE_FAR: f32 = 20.0;
const FOAM_WEB_FADE_NEAR: f32 = 20.0;
const FOAM_WEB_FADE_FAR: f32 = 65.0;
const FOAM_VEIL_WARP_SCALE: f32 = 0.45;
const FOAM_VEIL_SCALE: f32 = 0.9;
const FOAM_VEIL_WARP: f32 = 0.9;
const FOAM_VEIL_FLOOR: f32 = 0.15;
const FOAM_VEIL_CEIL: f32 = 0.72;
const FOAM_VEIL_MIX: f32 = 0.7;
const FOAM_WRAP_DIFFUSE: f32 = 0.65;
const FOAM_WRAP_BIAS: f32 = 0.35;
const FOAM_TINT_SKY: vec3<f32> = vec3<f32>(0.86, 0.93, 1.0);
const FOAM_BUMP_STEP: f32 = 0.08;
const FOAM_BUMP_GAIN: f32 = 0.35;
const BODY_CONTACT_BAND: f32 = 0.25;

fn crest_foam(tilt: f32) -> f32 {
    return smoothstep(FOAM_CREST_TILT_FLOOR, FOAM_CREST_TILT_CEIL, tilt);
}

fn shore_edge_mask(depth: f32, foam_width: f32) -> f32 {
    return max(1.0 - depth / foam_width, 0.0);
}

fn shore_foam_lip(depth: f32) -> f32 {
    return smoothstep(0.0, 0.035, depth);
}

fn river_edge_mask(speed: f32) -> f32 {
    return smoothstep(FOAM_RIVER_SPEED_FLOOR, FOAM_RIVER_SPEED_CEIL, speed);
}

fn body_contact_mask(distance: f32) -> f32 {
    return clamp(1.0 - smoothstep(0.0, BODY_CONTACT_BAND, abs(distance)), 0.0, 1.0);
}

fn sea_foam_flow(drift: vec2<f32>) -> vec2<f32> {
    return drift + FOAM_SEA_DRIFT;
}

fn flow_advect_uv(p: vec2<f32>, flow: vec2<f32>, time: f32) -> vec2<f32> {
    let speed = length(flow);
    if (speed <= FOAM_LACE_FLOW_MIN) {
        return p - flow * time;
    }
    let dir = flow / speed;
    let perp = vec2<f32>(-dir.y, dir.x);
    let stretched = dir * (dot(p, dir) * FOAM_LACE_STRETCH_ALONG)
        + perp * (dot(p, perp) * FOAM_LACE_STRETCH_ACROSS);
    let scroll = fract(time * speed * FOAM_LACE_CELL) / FOAM_LACE_CELL;
    return stretched - dir * scroll;
}

fn foam_lace_cell(p: vec2<f32>, footprint: f32) -> f32 {
    let web_fade = 1.0 - smoothstep(FOAM_WEB_FADE_NEAR, FOAM_WEB_FADE_FAR, footprint);
    let bubble_fade = 1.0 - smoothstep(FOAM_BUBBLE_FADE_NEAR, FOAM_BUBBLE_FADE_FAR, footprint);
    let web = cellular_seams_2d(p * FOAM_WEB_WEB, FOAM_WEB_WEB_SEAM) * web_fade;
    let bubbles = cellular_seams_2d(p * FOAM_WEB_BUBBLE, FOAM_WEB_BUBBLE_SEAM) * bubble_fade;
    return web * 0.6 + bubbles * 0.4;
}

fn foam_lace(p: vec2<f32>, flow: vec2<f32>, time: f32, footprint: f32) -> f32 {
    let drift = vec2<f32>(time * 0.05, time * -0.035);
    let warp = vec2<f32>(
        scrolling_fbm_2d(p * FOAM_WEB_LACE + drift, time),
        scrolling_fbm_2d(p * FOAM_WEB_LACE - drift, time),
    );
    let warped = p + (warp - 0.5) * FOAM_WEB_WARP;
    let froth = scrolling_fbm_2d(warped * FOAM_FROTH_SCALE - flow * time * FOAM_FROTH_TRAIL, time);
    let lace = foam_lace_cell(flow_advect_uv(warped, flow, time), footprint);
    return clamp(froth * FOAM_FROTH_WEIGHT + lace * FOAM_LACE_WEIGHT, 0.0, 1.0);
}

fn foam_normal_bump(p: vec2<f32>, flow: vec2<f32>, time: f32) -> vec2<f32> {
    let here = foam_lace(p, flow, time, FOAM_BUMP_STEP);
    let dx = foam_lace(p + vec2<f32>(FOAM_BUMP_STEP, 0.0), flow, time, FOAM_BUMP_STEP) - here;
    let dz = foam_lace(p + vec2<f32>(0.0, FOAM_BUMP_STEP), flow, time, FOAM_BUMP_STEP) - here;
    return vec2<f32>(dx, dz) * FOAM_BUMP_GAIN / FOAM_BUMP_STEP;
}

fn foam_subsurface(p: vec2<f32>, flow: vec2<f32>, time: f32) -> f32 {
    let warp = vec2<f32>(
        scrolling_fbm_2d(p * FOAM_VEIL_WARP_SCALE, time),
        scrolling_fbm_2d(p * FOAM_VEIL_WARP_SCALE + vec2<f32>(17.0, 3.0), time),
    );
    let warped = p + (warp - 0.5) * FOAM_VEIL_WARP;
    let bubbles = scrolling_fbm_2d(warped * FOAM_VEIL_SCALE - flow * time * 0.5, time);
    return smoothstep(FOAM_VEIL_FLOOR, FOAM_VEIL_CEIL, bubbles);
}

fn foam_veil_tint(veil: f32) -> vec3<f32> {
    return mix(dye.shallow * 1.35 + vec3<f32>(0.2), vec3<f32>(0.88, 0.95, 0.98), veil);
}

fn foam_veil_mix(veil: f32) -> f32 {
    return veil * FOAM_VEIL_MIX;
}

fn foam_surface_mask(edge: f32, lace: f32, strength: f32) -> f32 {
    let lace_mask = smoothstep(FOAM_PATTERN_FLOOR, FOAM_PATTERN_CEIL, lace);
    return clamp(strength * edge * edge * lace_mask * FOAM_DENSITY, 0.0, 1.0);
}

fn foam_sun_shade(normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let wrap = saturate(dot(normal, optics.sun_direction) * FOAM_WRAP_DIFFUSE + FOAM_WRAP_BIAS);
    return optics.sun_illuminance * wrap + optics.ambient_illuminance * FOAM_TINT_SKY;
}

fn apply_foam_roughness(roughness: f32, foam: f32) -> f32 {
    return mix(roughness, FOAM_ROUGHNESS, foam);
}

fn blend_foam_color(color: vec3<f32>, tint: vec3<f32>, foam: f32) -> vec3<f32> {
    return mix(color, tint, min(foam, FOAM_OPAQUE));
}
