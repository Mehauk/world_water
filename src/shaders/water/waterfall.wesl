import bevy_shader_kit::shaders::noise::cellular2d::cellular_seams_2d;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;

const CASCADE_FLOOR: f32 = 0.45;
const CASCADE_CEIL: f32 = 0.95;
const CURTAIN_U_SCALE: f32 = 2.4;
const CURTAIN_V_SCALE: f32 = 0.8;
const CURTAIN_FILAMENT_SCALE: f32 = 8.0;
const CURTAIN_FILAMENT_SEAM: f32 = 0.3;
const CURTAIN_STREAK_SCALE: f32 = 3.5;
const CURTAIN_SPEED: f32 = 0.75;
const BOIL_FREQ: f32 = 1.7;
const BOIL_SPEED: f32 = 2.4;
const BOIL_FROTH: f32 = 0.85;
const CURTAIN_DENSITY: f32 = 1.25;
const CURTAIN_FLOOR: f32 = 0.15;

fn cascade_amount(slope: f32) -> f32 {
    return smoothstep(CASCADE_FLOOR, CASCADE_CEIL, slope);
}

fn curtain_foam(chute: vec2<f32>, time: f32, cascade: f32) -> f32 {
    let scroll = chute.y - time * (0.25 + CURTAIN_SPEED * cascade);
    let sheet = scrolling_fbm_2d(vec2(chute.x * CURTAIN_U_SCALE, scroll * CURTAIN_V_SCALE), time * 0.5);
    let filaments = cellular_seams_2d(vec2(chute.x * CURTAIN_FILAMENT_SCALE, scroll * 3.0), CURTAIN_FILAMENT_SEAM);
    let streaks = scrolling_fbm_2d(vec2(chute.x * CURTAIN_STREAK_SCALE, scroll * 0.35), time * 0.8);
    let curtain = clamp(sheet * 0.5 + filaments * 0.3 + streaks * 0.4, 0.0, 1.0);
    let dense = mix(curtain, max(curtain, CURTAIN_FLOOR), CURTAIN_DENSITY - 1.0);
    return clamp(dense, 0.0, 1.0) * cascade;
}

fn boil_ripple(chute: vec2<f32>, time: f32, plunge: f32) -> f32 {
    let turbulence = scrolling_fbm_2d(chute * 1.5, time * 0.4);
    let rings = sin(chute.y * BOIL_FREQ - time * BOIL_SPEED + turbulence * 2.5);
    return clamp(rings, 0.0, 1.0) * plunge;
}

fn boil_froth(plunge: f32) -> f32 {
    return clamp(plunge * BOIL_FROTH, 0.0, 1.0);
}
