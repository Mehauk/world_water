import bevy_shader_kit::shaders::noise::cellular2d::cellular_seams_2d;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;
import bevy_shader_kit::shaders::shading::hemisphere::hemisphere_mix;

const FOAM_WEB_WARP: f32 = 0.7;
const FOAM_WEB_LACE: f32 = 0.5;
const FOAM_WEB_WEB: f32 = 3.1;
const FOAM_WEB_WEB_SEAM: f32 = 0.45;
const FOAM_WEB_BUBBLE: f32 = 9.0;
const FOAM_WEB_BUBBLE_SEAM: f32 = 0.5;
const FOAM_DENSITY: f32 = 3.0;
const FOAM_OPAQUE: f32 = 0.85;
const FOAM_TINT_SHADE: vec3<f32> = vec3<f32>(0.55, 0.62, 0.7);
const FOAM_TINT_SKY: vec3<f32> = vec3<f32>(0.86, 0.93, 1.0);
const FOAM_PATTERN_FLOOR: f32 = 0.8;
const FOAM_PATTERN_CEIL: f32 = 0.94;
const FOAM_CREST_TILT_FLOOR: f32 = 0.28;
const FOAM_CREST_TILT_CEIL: f32 = 0.55;

fn crest_foam(tilt: f32) -> f32 {
    return smoothstep(FOAM_CREST_TILT_FLOOR, FOAM_CREST_TILT_CEIL, tilt);
}

fn shore_edge_mask(depth: f32, foam_width: f32) -> f32 {
    return max(1.0 - depth / foam_width, 0.0);
}

fn shore_foam_lip(depth: f32) -> f32 {
    return smoothstep(0.0, 0.035, depth);
}

fn foam_web(p: vec2<f32>, time: f32) -> f32 {
    let drift = vec2<f32>(time * 0.05, time * -0.035);
    let warp = vec2<f32>(
        scrolling_fbm_2d(p * FOAM_WEB_LACE + drift, time),
        scrolling_fbm_2d(p * FOAM_WEB_LACE - drift, time),
    );
    let flow = p + (warp - 0.5) * FOAM_WEB_WARP;
    let fbm = scrolling_fbm_2d(flow * FOAM_WEB_LACE, time);
    let web = cellular_seams_2d(flow * FOAM_WEB_WEB, FOAM_WEB_WEB_SEAM);
    let bubbles = cellular_seams_2d(flow * FOAM_WEB_BUBBLE, FOAM_WEB_BUBBLE_SEAM);
    return clamp(fbm * 0.4 + web * 0.5 + bubbles * 0.25, 0.0, 1.0);
}

fn foam_noise_mask(edge: f32, pattern: f32, strength: f32, view_fade: f32) -> f32 {
    let lace = smoothstep(FOAM_PATTERN_FLOOR, FOAM_PATTERN_CEIL, pattern);
    return clamp(strength * edge * edge * lace * view_fade * FOAM_DENSITY, 0.0, 1.0);
}

const BODY_CONTACT_BAND: f32 = 0.25;

fn body_contact_mask(distance: f32) -> f32 {
    return clamp(1.0 - smoothstep(0.0, BODY_CONTACT_BAND, abs(distance)), 0.0, 1.0);
}

fn apply_foam_roughness(roughness: f32, foam: f32) -> f32 {
    return clamp(roughness + 0.45 * foam, 0.0, 1.0);
}

fn foam_surface_tint(normal: vec3<f32>) -> vec3<f32> {
    return hemisphere_mix(FOAM_TINT_SHADE, FOAM_TINT_SKY, normal);
}

fn blend_foam_color(color: vec3<f32>, tint: vec3<f32>, foam: f32) -> vec3<f32> {
    return mix(color, tint, min(foam, FOAM_OPAQUE));
}
