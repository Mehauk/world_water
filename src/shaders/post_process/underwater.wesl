import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;
import bevy_shader_kit::shaders::optics::scattering::{beer_lambert_in_scatter, schlick_phase};
import bevy_shader_kit::shaders::post_process::bindings::{
    depth_texture, near_plane_world, sample_scene_depth, scene_world_position, screen_sampler,
    screen_texture, view,
};
import package::shaders::water::optics_types::WaterOptics;
import package::shaders::water::swell_types::{SwellSet, swell_height};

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
const SLOPE_CLAMP: f32 = 4.0;
const FLAT_RAY: f32 = 1.0e-4;
const NO_CROSSING: f32 = 1.0e6;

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
    var t = max((surface_at_origin - origin.y) / ray.y, 0.0);
    for (var i: i32 = 0; i < 3; i = i + 1) {
        let surface = surface_height(origin.xz + ray.xz * t, settings.time);
        t = max((surface - origin.y) / ray.y, 0.0);
    }
    if (t <= 0.0) {
        return NO_CROSSING;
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

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let above = textureSampleLevel(screen_texture, screen_sampler, in.uv, 0.0);
    let lens = near_plane_world(in.uv);
    let origin = view.world_position;
    let ray = normalize(lens - origin);

    let surface_y = surface_height(lens.xz, settings.time);
    let submersion = surface_y - lens.y;
    let half_band = max(settings.meniscus_thickness * 0.1, 1.0e-4);

    var t_scene = settings.optics.max_depth;
    let depth = sample_scene_depth(in.position.xy);
    if (depth > 0.0) {
        t_scene = distance(origin, scene_world_position(in.uv, depth));
    }
    let span = underwater_span(origin, ray, t_scene);
    if (span <= 0.0 && submersion <= -settings.meniscus_thickness) {
        return above;
    }

    let fade = smoothstep(half_band, half_band + DISTORTION_FADE, submersion);
    let ripple = scrolling_fbm_2d(lens.xz * DISTORTION_WAVE_SCALE + ray.xz, settings.time) - 0.5;
    let offset = ray.xz * ripple * settings.distortion_strength * fade;
    let scene = textureSampleLevel(screen_texture, screen_sampler, in.uv + offset, 0.0);

    let extinction = settings.optics.scattering + settings.optics.absorption;
    let transmittance = exp(-extinction * span);
    let phase_value = schlick_phase(settings.optics.phase_g, dot(settings.optics.sun_direction, ray));
    let scatter_depth = max(settings.water_height - (origin.y + ray.y * span * 0.5), 0.0);
    let downwelling = exp(-extinction * scatter_depth);
    let shaft_dot = pow(max(dot(-ray, settings.optics.sun_direction), 0.0), max(settings.shaft_anisotropy, 1.0));
    let shaft_depth = max(settings.water_height - origin.y, 0.0);
    let shafts = shaft_dot * exp(-shaft_depth / max(settings.shaft_range, 0.1)) * settings.shaft_gain;
    let in_scatter = beer_lambert_in_scatter(
        settings.optics.scattering,
        settings.optics.absorption,
        span,
        settings.optics.sun_illuminance * downwelling,
        settings.optics.ambient_illuminance * downwelling,
        phase_value + shafts,
        0.0,
    );

    let band = smoothstep(1.0, 0.0, abs(submersion) / max(settings.meniscus_thickness, 1.0e-4));
    let body = scene.rgb * transmittance + in_scatter;
    let color = mix(body, settings.meniscus_color, band * MENISCUS_GAIN);
    return vec4<f32>(color, above.a);
}
