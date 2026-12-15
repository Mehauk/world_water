import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;
import bevy_shader_kit::shaders::optics::scattering::{beer_lambert_in_scatter, schlick_phase};
import bevy_shader_kit::shaders::post_process::bindings::{
    depth_texture, near_plane_world, sample_scene_depth, scene_world_position, screen_sampler,
    screen_texture, view,
};
import package::shaders::water::caustics_core::caustic_pattern_at;
import package::shaders::water::optics_types::WaterOptics;
import package::shaders::water::swell_types::{SwellSet, swell_height, swell_normal};

struct UnderwaterSettings {
    optics: WaterOptics,
    swells: SwellSet,
    water_height: f32,
    time: f32,
    meniscus_thickness: f32,
    distortion_strength: f32,
    enabled: u32,
    fft_swell_height: f32,
    fft_on: f32,
    fft_swell_slope: vec2<f32>,
    shaft_gain: f32,
    shaft_anisotropy: f32,
    shaft_range: f32,
    meniscus_color: vec3<f32>,
    eye_sub: f32,
}

@group(0) @binding(4) var<uniform> settings: UnderwaterSettings;
@group(1) @binding(0) var water_prepass_texture: texture_2d<f32>;
@group(1) @binding(1) var water_prepass_sampler: sampler;
@group(1) @binding(2) var terrain_height_texture: texture_2d<f32>;

const DISTORTION_FADE: f32 = 0.35;
const DISTORTION_WAVE_SCALE: f32 = 1.5;
const MENISCUS_GAIN: f32 = 0.35;
const MENISCUS_GLOW_POWER: f32 = 24.0;
const MENISCUS_GLOW_GAIN: f32 = 0.6;
const MENISCUS_PINCH: f32 = 0.3;
const MENISCUS_PINCH_MAX: f32 = 0.02;
const UV_PROBE: f32 = 0.02;
const SLOPE_CLAMP: f32 = 4.0;
const NO_CROSSING: f32 = 1.0e6;
const CAUSTIC_SCALE: f32 = 1.4;
const CAUSTIC_SPEED: f32 = 0.6;
const CAUSTIC_SHARPNESS: f32 = 3.0;
const CAUSTIC_GAIN: f32 = 0.7;
const CAUSTIC_DISPERSION: f32 = 0.02;
const SHAFT_SCALE: f32 = 0.05;
const SHAFT_STRETCH: f32 = 0.3;
const SHAFT_PATTERN_MEAN: f32 = 0.28;
const SHAFT_CONTRAST: f32 = 2.0;

fn surface_height(p: vec2<f32>, time: f32) -> f32 {
    let legacy = swell_height(settings.swells, p, time, 0.0);
    let span = p - view.world_position.xz;
    let reach = min(1.0, SLOPE_CLAMP / max(length(span), 1.0e-4));
    let fft = settings.fft_swell_height + dot(settings.fft_swell_slope, span * reach);
    return settings.water_height + mix(legacy, fft, settings.fft_on);
}

fn meniscus_pinch(uv: vec2<f32>, submersion: f32) -> f32 {
    let probe = near_plane_world(uv + vec2<f32>(0.0, UV_PROBE));
    let rise = surface_height(probe.xz, settings.time) - probe.y - submersion;
    if (abs(rise) < 1.0e-5) {
        return 0.0;
    }
    return clamp(-submersion * UV_PROBE / rise, -MENISCUS_PINCH_MAX, MENISCUS_PINCH_MAX);
}

fn projected_caustics(hit: vec3<f32>, time: f32, extinction: vec3<f32>, surface_gap: f32) -> vec3<f32> {
    let up = settings.optics.sun_direction;
    if (up.y < 0.1) {
        return vec3<f32>(0.0);
    }
    var below: f32 = surface_height(hit.xz, time) - hit.y;
    if (surface_gap >= 0.0) {
        below = surface_gap;
    }
    if (below <= 0.0) {
        return vec3<f32>(0.0);
    }
    let travel = below / up.y;
    let focus = hit.xz + up.xz * travel;
    let drift = up.xz * travel * CAUSTIC_DISPERSION;
    let pattern = vec3<f32>(
        caustic_pattern_at(focus + drift, time, CAUSTIC_SCALE, CAUSTIC_SPEED, CAUSTIC_SHARPNESS),
        caustic_pattern_at(focus, time, CAUSTIC_SCALE, CAUSTIC_SPEED, CAUSTIC_SHARPNESS),
        caustic_pattern_at(focus - drift, time, CAUSTIC_SCALE, CAUSTIC_SPEED, CAUSTIC_SHARPNESS),
    );
    return pattern * exp(-extinction * below) * CAUSTIC_GAIN;
}

fn shaft_side(axis: vec3<f32>) -> vec3<f32> {
    if (abs(axis.z) > 0.9) {
        return vec3<f32>(1.0, 0.0, 0.0);
    }
    return normalize(cross(axis, vec3<f32>(0.0, 0.0, 1.0)));
}

fn light_shafts(mid: vec3<f32>, sun: vec3<f32>, time: f32) -> f32 {
    let axis = normalize(sun);
    let along = dot(mid, axis);
    let lateral = mid - axis * along;
    let sample = vec2<f32>(dot(lateral, shaft_side(axis)), along * SHAFT_STRETCH) * SHAFT_SCALE;
    return (scrolling_fbm_2d(sample, time) - SHAFT_PATTERN_MEAN) * SHAFT_CONTRAST;
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let above = textureSampleLevel(screen_texture, screen_sampler, in.uv, 0.0);
    if (settings.enabled == 0u) {
        return above;
    }
    let origin = view.world_position;
    let lens = near_plane_world(in.uv);
    let ray = normalize(lens - origin);
    let near = view.clip_from_view[3][2];
    let eye_dist = length(lens - origin);

    let prepass = textureSampleLevel(water_prepass_texture, water_prepass_sampler, in.uv, 0.0);
    var facing: f32 = 0.0;
    if (prepass.g > 0.5) {
        facing = 1.0;
    } else if (prepass.g < -0.5) {
        facing = -1.0;
    }
    var t_water: f32 = NO_CROSSING;
    if (facing != 0.0) {
        t_water = near / max(prepass.r, 1.0e-6);
    }
    let underwater = settings.eye_sub > 0.0;
    var submersion: f32 = 0.0;
    if (facing != 0.0) {
        submersion = -facing * (t_water - eye_dist);
    } else if (underwater) {
        submersion = settings.optics.max_depth;
    }
    let half_band = max(settings.meniscus_thickness * 0.1, 1.0e-4);
    let fade = smoothstep(half_band, half_band + DISTORTION_FADE, submersion);

    let ripple = scrolling_fbm_2d(lens.xz * DISTORTION_WAVE_SCALE + ray.xz, settings.time) - 0.5;
    let offset = ray.xz * ripple * settings.distortion_strength * fade;
    var band: f32 = 0.0;
    if (facing != 0.0) {
        band = 1.0 - smoothstep(0.0, max(settings.meniscus_thickness, 1.0e-3), abs(t_water - eye_dist));
    }
    let pinch = meniscus_pinch(in.uv, submersion) * band * MENISCUS_PINCH;
    let inset = vec2<f32>(0.5) / max(view.viewport.zw, vec2<f32>(1.0));
    let uv = clamp(in.uv + offset + vec2<f32>(0.0, pinch), inset, vec2<f32>(1.0) - inset);

    let wet = near_plane_world(uv);
    let wet_ray = normalize(wet - origin);

    var t_scene: f32 = settings.optics.max_depth;
    var hit = wet;
    let scene_depth = sample_scene_depth(in.position.xy + offset * view.viewport.zw);
    if (scene_depth > 0.0) {
        hit = scene_world_position(uv, scene_depth);
        t_scene = distance(origin, hit);
    }
    var span: f32 = 0.0;
    if (facing < 0.0) {
        span = clamp(min(t_water, t_scene), 0.0, settings.optics.max_depth);
    } else if (facing == 0.0 && underwater) {
        span = min(t_scene, settings.optics.max_depth);
    }
    if (span <= 0.0 && submersion <= -settings.meniscus_thickness) {
        return above;
    }
    var surface_gap: f32 = -1.0;
    if (facing < 0.0) {
        surface_gap = max((t_water - t_scene) * wet_ray.y, 0.0);
    }

    let scene = textureSampleLevel(screen_texture, screen_sampler, uv, 0.0);

    let extinction = settings.optics.scattering + settings.optics.absorption;
    let transmittance = exp(-extinction * span);
    let phase_value = schlick_phase(settings.optics.phase_g, dot(settings.optics.sun_direction, wet_ray));
    let scatter_depth = max(settings.water_height - (origin.y + wet_ray.y * span * 0.5), 0.0);
    let downwelling = exp(-extinction * scatter_depth);
    let shaft_dot = pow(max(dot(-wet_ray, settings.optics.sun_direction), 0.0), max(settings.shaft_anisotropy, 1.0));
    let shaft_depth = max(settings.water_height - origin.y, 0.0);
    let shaft_mid = origin + wet_ray * min(span, max(settings.shaft_range, 0.1));
    let shaft_path = smoothstep(0.0, max(settings.shaft_range, 0.1), span);
    let shafts = shaft_dot * exp(-shaft_depth / max(settings.shaft_range, 0.1)) * shaft_path * settings.shaft_gain * light_shafts(shaft_mid, settings.optics.sun_direction, settings.time);
    let in_scatter = beer_lambert_in_scatter(
        settings.optics.scattering,
        settings.optics.absorption,
        span,
        settings.optics.sun_illuminance * downwelling,
        settings.optics.ambient_illuminance * downwelling,
        phase_value + shafts,
        0.0,
    );

    let caustic = projected_caustics(hit, settings.time, extinction, surface_gap) * fade;
    let body = scene.rgb * transmittance * (1.0 + caustic) + in_scatter;

    let fft_normal = normalize(vec3<f32>(-settings.fft_swell_slope.x, 1.0, -settings.fft_swell_slope.y));
    let surf_n = select(swell_normal(settings.swells, wet.xz, settings.time, 0.0), fft_normal, settings.fft_on > 0.5);
    let glint = pow(max(dot(reflect(-wet_ray, surf_n), settings.optics.sun_direction), 0.0), MENISCUS_GLOW_POWER);
    let tint = settings.meniscus_color * (settings.optics.ambient_illuminance + settings.optics.sun_illuminance * (glint * MENISCUS_GLOW_GAIN));
    let color = mix(body, tint, band * MENISCUS_GAIN);
    return vec4<f32>(color, above.a);
}
