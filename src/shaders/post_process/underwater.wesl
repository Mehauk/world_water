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
}

@group(0) @binding(4) var<uniform> settings: UnderwaterSettings;

const DISTORTION_FADE: f32 = 0.35;
const DISTORTION_WAVE_SCALE: f32 = 1.5;
const MENISCUS_GAIN: f32 = 0.35;
const MENISCUS_GLOW_POWER: f32 = 24.0;
const MENISCUS_GLOW_GAIN: f32 = 0.6;
const MENISCUS_PINCH: f32 = 0.3;
const MENISCUS_PINCH_MAX: f32 = 0.02;
const MENISCUS_GRAZE: f32 = 0.06;
const UV_PROBE: f32 = 0.02;
const SLOPE_CLAMP: f32 = 4.0;
const FLAT_RAY: f32 = 1.0e-4;
const NO_CROSSING: f32 = 1.0e6;
const CROSSING_RELAX: f32 = 0.5;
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

fn surface_crossing(origin: vec3<f32>, ray: vec3<f32>, surface_at_origin: f32) -> f32 {
    if (settings.fft_on > 0.5) {
        let slope = clamp(settings.fft_swell_slope, vec2<f32>(-SLOPE_CLAMP), vec2<f32>(SLOPE_CLAMP));
        let denom = ray.y - dot(slope, ray.xz);
        if (abs(denom) < 1.0e-6) {
            return NO_CROSSING;
        }
        let t = (surface_at_origin - origin.y) / denom;
        if (t < 0.0) {
            return NO_CROSSING;
        }
        return t;
    }
    var t = (surface_at_origin - origin.y) / ray.y;
    if (t <= 0.0) {
        return NO_CROSSING;
    }
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let surface = surface_height(origin.xz + ray.xz * t, settings.time);
        let step = (surface - origin.y) / ray.y;
        if (step <= 0.0) {
            break;
        }
        t = mix(t, step, CROSSING_RELAX);
    }
    return t;
}

fn underwater_span(origin: vec3<f32>, ray: vec3<f32>, t_scene: f32) -> f32 {
    let surface_at_origin = surface_height(origin.xz, settings.time);
    var t_enter = NO_CROSSING;
    var t_exit = NO_CROSSING;
    if (origin.y < surface_at_origin) {
        t_enter = 0.0;
        if (ray.y > FLAT_RAY) {
            t_exit = surface_crossing(origin, ray, surface_at_origin);
        }
    } else if (ray.y < -FLAT_RAY) {
        t_enter = surface_crossing(origin, ray, surface_at_origin);
    }
    return max(min(min(t_scene, t_exit) - t_enter, settings.optics.max_depth), 0.0);
}

fn surface_grazing(ray: vec3<f32>) -> f32 {
    let slope = clamp(settings.fft_swell_slope, vec2<f32>(-SLOPE_CLAMP), vec2<f32>(SLOPE_CLAMP));
    return abs(ray.y - dot(slope, ray.xz));
}

fn meniscus_pinch(uv: vec2<f32>, submersion: f32) -> f32 {
    let probe = near_plane_world(uv + vec2<f32>(0.0, UV_PROBE));
    let rise = surface_height(probe.xz, settings.time) - probe.y - submersion;
    if (abs(rise) < 1.0e-5) {
        return 0.0;
    }
    return clamp(-submersion * UV_PROBE / rise, -MENISCUS_PINCH_MAX, MENISCUS_PINCH_MAX);
}

fn projected_caustics(hit: vec3<f32>, time: f32, extinction: vec3<f32>) -> vec3<f32> {
    let up = settings.optics.sun_direction;
    if (up.y < 0.1) {
        return vec3<f32>(0.0);
    }
    let below = surface_height(hit.xz, time) - hit.y;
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

    let surface_y = surface_height(lens.xz, settings.time);
    let submersion = surface_y - lens.y;
    let half_band = max(settings.meniscus_thickness * 0.1, 1.0e-4);
    let eye_sub = surface_height(origin.xz, settings.time) - origin.y;
    let eye_near = 1.0 - smoothstep(0.0, max(settings.meniscus_thickness, 1.0e-3), abs(eye_sub));
    let band = eye_near * (1.0 - smoothstep(0.0, MENISCUS_GRAZE, surface_grazing(ray)));
    let fade = smoothstep(half_band, half_band + DISTORTION_FADE, submersion);

    let ripple = scrolling_fbm_2d(lens.xz * DISTORTION_WAVE_SCALE + ray.xz, settings.time) - 0.5;
    let offset = ray.xz * ripple * settings.distortion_strength * fade;
    let pinch = meniscus_pinch(in.uv, submersion) * band * MENISCUS_PINCH;
    let inset = vec2<f32>(0.5) / max(view.viewport.zw, vec2<f32>(1.0));
    let uv = clamp(in.uv + offset + vec2<f32>(0.0, pinch), inset, vec2<f32>(1.0) - inset);

    let wet = near_plane_world(uv);
    let wet_ray = normalize(wet - origin);
    let wet_sub = surface_height(wet.xz, settings.time) - wet.y;

    var t_scene = settings.optics.max_depth;
    var hit = wet;
    let scene_depth = sample_scene_depth(in.position.xy + offset * view.viewport.zw);
    if (scene_depth > 0.0) {
        hit = scene_world_position(uv, scene_depth);
        t_scene = distance(origin, hit);
    }
    let span = underwater_span(origin, wet_ray, t_scene);
    if (span <= 0.0 && wet_sub <= -settings.meniscus_thickness) {
        return above;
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
        min(settings.optics.sun_illuminance, vec3<f32>(1.0)) * downwelling,
        settings.optics.ambient_illuminance * downwelling,
        phase_value + shafts,
        0.0,
    );

    let caustic = projected_caustics(hit, settings.time, extinction) * fade;
    let body = scene.rgb * transmittance * (1.0 + caustic) + in_scatter;

    let fft_normal = normalize(vec3<f32>(-settings.fft_swell_slope.x, 1.0, -settings.fft_swell_slope.y));
    let surf_n = select(swell_normal(settings.swells, wet.xz, settings.time, 0.0), fft_normal, settings.fft_on > 0.5);
    let glint = pow(max(dot(reflect(-wet_ray, surf_n), settings.optics.sun_direction), 0.0), MENISCUS_GLOW_POWER);
    let tint = settings.meniscus_color * (settings.optics.ambient_illuminance + min(settings.optics.sun_illuminance, vec3<f32>(1.0)) * (glint * MENISCUS_GLOW_GAIN));
    let color = mix(body, tint, band * MENISCUS_GAIN);
    return vec4<f32>(color, above.a);
}
