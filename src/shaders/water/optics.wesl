import bevy_shader_kit::shaders::optics::fresnel::fresnel_schlick;
import bevy_shader_kit::shaders::optics::refraction::snell_refract;
import bevy_shader_kit::shaders::optics::scattering::{beer_lambert_in_scatter, schlick_phase};
import bevy_shader_kit::shaders::sky::sky_eval::sky_radiance;
import package::shaders::water::optics_types::WaterOptics;

const WATER_IOR: f32 = 1.333;
const WATER_F0: f32 = 0.02;
const SKY_HORIZON_POWER: f32 = 1.0;
const SKY_GLOW_POWER: f32 = 10.0;
const SKY_GLOW_GAIN: f32 = 1.0;
const SKY_DOWN_DAMP: f32 = 0.35;
const SKY_DOWN_HORIZON_WEIGHT: f32 = 0.7;
const SKY_DOWN_GAIN: f32 = 0.9;

fn sky_downwelling(optics: WaterOptics) -> vec3<f32> {
    return mix(optics.sky_zenith, optics.sky_horizon, SKY_DOWN_HORIZON_WEIGHT) * SKY_DOWN_GAIN;
}

fn water_volume_in_scatter(
    view_dir: vec3<f32>,
    normal: vec3<f32>,
    depth: f32,
    optics: WaterOptics,
) -> vec3<f32> {
    let under_dir = snell_refract(view_dir, normal, 1.0 / WATER_IOR);
    let phase_value = schlick_phase(optics.phase_g, dot(optics.sun_direction, under_dir));
    let ndv = max(dot(normal, view_dir), 0.0);
    let fresnel = fresnel_schlick(WATER_F0, ndv);
    return beer_lambert_in_scatter(
        optics.scattering,
        optics.absorption,
        depth,
        min(optics.sun_illuminance, vec3<f32>(1.0)),
        optics.ambient_illuminance + sky_downwelling(optics),
        phase_value,
        fresnel,
    );
}

fn sky_reflection(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let glow_tint = min(optics.sun_illuminance, vec3<f32>(1.0)) * SKY_GLOW_GAIN;
    let sky = sky_radiance(
        ray,
        optics.sky_zenith,
        optics.sky_horizon,
        optics.sun_direction,
        glow_tint,
        SKY_HORIZON_POWER,
        SKY_GLOW_POWER,
    );
    let damp = mix(SKY_DOWN_DAMP, 1.0, smoothstep(-0.4, 0.0, ray.y));
    return sky * damp;
}

fn sky_reflectance(normal: vec3<f32>, view_dir: vec3<f32>) -> f32 {
    return fresnel_schlick(WATER_F0, max(dot(normal, view_dir), 0.0));
}

fn reflection_eye(eye: vec3<f32>, surface: vec3<f32>, view_dir: vec3<f32>, sphere: vec4<f32>, enabled: f32) -> vec3<f32> {
    if (enabled <= 0.5) {
        return view_dir;
    }
    let up = normalize(surface - sphere.xyz);
    let to_eye = eye - surface;
    let lateral = length(to_eye - up * dot(to_eye, up));
    let radius = sphere.w;
    let sagitta = radius - sqrt(max(radius * radius - lateral * lateral, 0.0));
    return normalize(to_eye - up * sagitta);
}

fn water_internal_fresnel(ndv: f32, cos_t: f32, eta: f32) -> f32 {
    let ci = max(ndv, 1.0e-4);
    let ct = max(cos_t, 0.0);
    let rs = (eta * ci - ct) / max(eta * ci + ct, 1.0e-4);
    let rp = (eta * ct - ci) / max(eta * ct + ci, 1.0e-4);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

fn sky_window(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = snell_refract(view_dir, normal, WATER_IOR);
    let glow_tint = min(optics.sun_illuminance, vec3<f32>(1.0)) * SKY_GLOW_GAIN;
    return sky_radiance(
        ray,
        optics.sky_zenith,
        optics.sky_horizon,
        optics.sun_direction,
        glow_tint,
        SKY_HORIZON_POWER,
        SKY_GLOW_POWER,
    );
}

fn underwater_reflection(view_dir: vec3<f32>, normal: vec3<f32>, column: f32, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let phase_value = schlick_phase(optics.phase_g, dot(optics.sun_direction, ray));
    let scatter = beer_lambert_in_scatter(
        optics.scattering,
        optics.absorption,
        column,
        min(optics.sun_illuminance, vec3<f32>(1.0)),
        optics.ambient_illuminance,
        phase_value,
        0.0,
    );
    let depth_shade = 0.5 + 0.5 * smoothstep(-1.0, 0.2, ray.y);
    let glint = pow(max(dot(ray, optics.sun_direction), 0.0), SKY_GLOW_POWER);
    let sun = min(optics.sun_illuminance, vec3<f32>(1.0)) * (glint * SKY_GLOW_GAIN);
    return scatter * depth_shade + sun * depth_shade;
}
