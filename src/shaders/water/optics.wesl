import bevy_shader_kit::shaders::optics::fresnel::fresnel_schlick;
import bevy_shader_kit::shaders::optics::refraction::snell_refract;
import bevy_shader_kit::shaders::optics::scattering::{beer_lambert_in_scatter, schlick_phase};
import package::shaders::water::optics_types::WaterOptics;

const WATER_IOR: f32 = 1.333;
const WATER_F0: f32 = 0.02;
const SKY_HORIZON_POWER: f32 = 0.45;
const SKY_GLOW_POWER: f32 = 24.0;
const SKY_GLOW_GAIN: f32 = 0.6;
const SKY_DOWN_DAMP: f32 = 0.35;

fn water_volume_in_scatter(
    view_dir: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
    scattering: vec3<f32>,
    absorption: vec3<f32>,
    sun_direction: vec3<f32>,
    sun_illuminance: vec3<f32>,
    ambient_illuminance: vec3<f32>,
    phase_g: f32,
) -> vec3<f32> {
    let under_dir = snell_refract(view_dir, normal, 1.0 / WATER_IOR);
    let phase_value = schlick_phase(phase_g, dot(sun_direction, under_dir));
    let ndv = max(dot(normal, view_dir), 0.0);
    let fresnel = fresnel_schlick(WATER_F0, ndv);
    return beer_lambert_in_scatter(
        scattering,
        absorption,
        depth,
        sun_illuminance,
        ambient_illuminance,
        phase_value,
        fresnel,
    );
}

fn sky_reflection(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let gradient = pow(clamp(ray.y, 0.0, 1.0), SKY_HORIZON_POWER);
    let glow = pow(max(dot(ray, optics.sun_direction), 0.0), SKY_GLOW_POWER);
    let sun = min(optics.sun_illuminance, vec3<f32>(1.0)) * (glow * SKY_GLOW_GAIN);
    let sky = mix(optics.sky_horizon, optics.sky_zenith, gradient) + sun;
    let damp = mix(SKY_DOWN_DAMP, 1.0, smoothstep(-0.4, 0.0, ray.y));
    return sky * fresnel_schlick(WATER_F0, max(dot(normal, view_dir), 0.0)) * damp;
}

fn sphere_corrected_eye(eye: vec3<f32>, center: vec3<f32>, radius: f32, view_dir: vec3<f32>) -> vec3<f32> {
    let ec = eye - center;
    let f = dot(view_dir, ec);
    let g = dot(ec, ec) - radius * radius;
    let t = sqrt(max(f * f - g, 0.0)) - f;
    return ec + view_dir * t;
}

fn reflection_eye(eye: vec3<f32>, surface: vec3<f32>, view_dir: vec3<f32>, sphere: vec4<f32>, enabled: f32) -> vec3<f32> {
    if (enabled <= 0.5) {
        return view_dir;
    }
    let to_surface = normalize(surface - eye);
    let corrected = sphere_corrected_eye(eye, sphere.xyz, sphere.w, to_surface) + sphere.xyz;
    return normalize(corrected - surface);
}

fn water_internal_fresnel(ndv: f32, cos_t: f32) -> f32 {
    return fresnel_schlick(WATER_F0, min(ndv, cos_t));
}

fn underwater_reflection(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let phase_value = schlick_phase(optics.phase_g, dot(optics.sun_direction, ray));
    let scatter = beer_lambert_in_scatter(
        optics.scattering,
        optics.absorption,
        optics.max_depth,
        optics.sun_illuminance,
        optics.ambient_illuminance,
        phase_value,
        0.0,
    );
    let depth_shade = 0.5 + 0.5 * smoothstep(-1.0, 0.2, ray.y);
    let glint = pow(max(dot(ray, optics.sun_direction), 0.0), SKY_GLOW_POWER);
    let sun = min(optics.sun_illuminance, vec3<f32>(1.0)) * (glint * SKY_GLOW_GAIN);
    return scatter * depth_shade + sun * depth_shade;
}
