import bevy_shader_kit::shaders::noise::cellular2d::cellular_seams_2d;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;
import bevy_shader_kit::shaders::shading::hemisphere::hemisphere_mix;

const FOAM_WEB_FINE: f32 = 3.1;
const FOAM_WEB_BROAD: f32 = 1.5;
const FOAM_WEB_FINE_SEAM: f32 = 0.45;
const FOAM_WEB_BROAD_SEAM: f32 = 0.6;
const FOAM_WEB_GRAIN: f32 = 2.2;
const FOAM_DENSITY: f32 = 0.85;
const FOAM_OPAQUE: f32 = 0.85;
const FOAM_TINT_SHADE: f32 = 0.35;
const FOAM_TINT_SKY: f32 = 0.72;

fn shore_edge_mask(depth: f32, foam_width: f32) -> f32 {
    return max(1.0 - depth / foam_width, 0.0);
}

fn shore_foam_lip(depth: f32) -> f32 {
    return smoothstep(0.0, 0.035, depth);
}

fn foam_web(p: vec2<f32>, time: f32) -> f32 {
    let drift = vec2<f32>(time * 0.05, time * -0.035);
    let fine = cellular_seams_2d(p * FOAM_WEB_FINE + drift, FOAM_WEB_FINE_SEAM);
    let broad = cellular_seams_2d(p * FOAM_WEB_BROAD - drift * 0.6, FOAM_WEB_BROAD_SEAM);
    let lace = clamp(fine + broad, 0.0, 1.0);
    let grain = scrolling_fbm_2d(p * FOAM_WEB_GRAIN, time);
    return clamp(grain * 0.55 + lace * 0.75, 0.0, 1.0);
}

fn foam_noise_mask(edge: f32, pattern: f32, strength: f32, view_fade: f32) -> f32 {
    return clamp(strength * edge * edge * (0.2 + 0.8 * pattern) * view_fade * FOAM_DENSITY, 0.0, 1.0);
}

const BODY_CONTACT_BAND: f32 = 0.25;

fn body_contact_mask(distance: f32) -> f32 {
    return clamp(1.0 - smoothstep(0.0, BODY_CONTACT_BAND, abs(distance)), 0.0, 1.0);
}

fn apply_foam_roughness(roughness: f32, foam: f32) -> f32 {
    return clamp(roughness + 0.6 * foam, 0.0, 1.0);
}

fn foam_surface_tint(normal: vec3<f32>) -> vec3<f32> {
    return hemisphere_mix(vec3<f32>(FOAM_TINT_SHADE), vec3<f32>(FOAM_TINT_SKY), normal);
}

fn blend_foam_color(color: vec3<f32>, tint: vec3<f32>, foam: f32) -> vec3<f32> {
    return mix(color, tint, min(foam, FOAM_OPAQUE));
}
