import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
import bevy_pbr::render::view_transformations::direction_world_to_view;
import bevy_pbr::render::view_transformations::ndc_to_uv;
import bevy_pbr::render::view_transformations::position_view_to_ndc;
import bevy_pbr::render::view_transformations::position_world_to_view;
import bevy_shader_kit::shaders::optics::fresnel::fresnel_schlick;
import bevy_shader_kit::shaders::optics::refraction::snell_refract;
import bevy_shader_kit::shaders::optics::scattering::{beer_lambert_in_scatter, schlick_phase};
import bevy_shader_kit::shaders::sky::sky_eval::sky_radiance;
import package::shaders::water::optics_types::WaterOptics;
import package::shaders::water::types::water;
@if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE)
import bevy_pbr::prepass::utils::prepass_depth;
@if(VIEW_TRANSMISSION_TEXTURE)
import bevy_pbr::render::mesh_view_bindings::view_transmission_texture;
@if(VIEW_TRANSMISSION_TEXTURE)
import bevy_pbr::render::mesh_view_bindings::view_transmission_sampler;

const WATER_IOR: f32 = 1.333;
const WATER_F0: f32 = 0.02;
const SKY_HORIZON_POWER: f32 = 1.0;
const SKY_GLOW_POWER: f32 = 10.0;
const SKY_GLOW_GAIN: f32 = 1.0;
const SKY_REFLECTION_MIN_HEIGHT: f32 = 0.12;
const SKY_MIRROR_SIGMA: f32 = 0.24;
const SKY_SECOND_BOUNCE_GAIN: f32 = 0.45;
const SKY_DIP_FULL: f32 = 0.25;
const SKY_WINDOW_SIGMA: f32 = 0.26;
const SKY_WINDOW_SUN_GAIN: f32 = 0.55;
const WINDOW_TIR_SIGMA: f32 = 0.22;
const SKY_DOWN_HORIZON_WEIGHT: f32 = 0.7;
const SKY_DOWN_GAIN: f32 = 0.9;

fn finite_radiance(radiance: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), radiance, radiance >= vec3<f32>(0.0));
}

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
        optics.sun_illuminance,
        optics.ambient_illuminance + sky_downwelling(optics),
        phase_value,
        fresnel,
    );
}

fn sky_facet(ray: vec3<f32>, optics: WaterOptics, glow_tint: vec3<f32>) -> vec3<f32> {
    if (ray.y > 0.0) {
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
    let grazing = sky_radiance(
        normalize(vec3<f32>(ray.x, SKY_REFLECTION_MIN_HEIGHT, ray.z)),
        optics.sky_zenith,
        optics.sky_horizon,
        optics.sun_direction,
        glow_tint,
        SKY_HORIZON_POWER,
        SKY_GLOW_POWER,
    );
    let dip = smoothstep(0.0, SKY_DIP_FULL, -ray.y);
    return mix(grazing, sky_downwelling(optics) * SKY_SECOND_BOUNCE_GAIN, dip);
}

fn sky_reflection(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let glow_tint = optics.sun_illuminance * SKY_GLOW_GAIN;
    let spread = SKY_MIRROR_SIGMA * (0.5 + water.wave_energy);
    let along = sqrt(max(1.0 - spread * spread, 0.0));
    let upper = normalize(ray * along + vec3<f32>(0.0, spread, 0.0));
    let lower = normalize(ray * along - vec3<f32>(0.0, spread, 0.0));
    return 0.5 * (sky_facet(upper, optics, glow_tint) + sky_facet(lower, optics, glow_tint));
}

fn sky_reflectance(normal: vec3<f32>, view_dir: vec3<f32>) -> f32 {
    return fresnel_schlick(WATER_F0, max(dot(normal, view_dir), 0.0));
}

const SUN_GLINT_POWER: f32 = 140.0;
const SUN_GLINT_GAIN: f32 = 1.0;

fn sun_glint_align(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> f32 {
    return dot(reflect(-view_dir, normal), optics.sun_direction);
}

fn sun_glint(view_dir: vec3<f32>, glint_normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let align = max(dot(reflect(-view_dir, glint_normal), optics.sun_direction), 0.0);
    let facet_fresnel = fresnel_schlick(WATER_F0, max(dot(glint_normal, view_dir), 0.0));
    return optics.sun_illuminance * SUN_GLINT_GAIN * facet_fresnel * pow(align, SUN_GLINT_POWER);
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

fn facet_cosines(ndv: f32, spread: f32) -> vec2<f32> {
    let ci = clamp(ndv, 1.0e-4, 1.0);
    let st = sqrt(max(1.0 - ci * ci, 0.0));
    let cd = sqrt(max(1.0 - spread * spread, 0.0));
    return vec2<f32>(
        clamp(ci * cd + st * spread, 0.0, 1.0),
        clamp(ci * cd - st * spread, 0.0, 1.0),
    );
}

fn water_internal_fresnel_rough(ndv: f32, eta: f32) -> f32 {
    let facets = facet_cosines(ndv, WINDOW_TIR_SIGMA * (0.5 + water.wave_energy));
    let near_k = max(1.0 - eta * eta * (1.0 - facets.x * facets.x), 0.0);
    let far_k = max(1.0 - eta * eta * (1.0 - facets.y * facets.y), 0.0);
    return 0.5 * (
        water_internal_fresnel(facets.x, sqrt(near_k), eta)
        + water_internal_fresnel(facets.y, sqrt(far_k), eta)
    );
}

fn sky_window_facet(ray: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let glow_tint = optics.sun_illuminance * SKY_WINDOW_SUN_GAIN;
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

fn sky_window(view_dir: vec3<f32>, normal: vec3<f32>, optics: WaterOptics) -> vec3<f32> {
    let ray = snell_refract(view_dir, normal, WATER_IOR);
    let spread = SKY_WINDOW_SIGMA * (0.5 + water.wave_energy);
    let along = sqrt(max(1.0 - spread * spread, 0.0));
    let helper = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(ray.y) < 0.9);
    let axis_a = normalize(cross(ray, helper));
    let axis_b = cross(ray, axis_a);
    let stem = ray * along;
    return 0.25 * (
        sky_window_facet(normalize(stem + axis_a * spread), optics)
        + sky_window_facet(normalize(stem - axis_a * spread), optics)
        + sky_window_facet(normalize(stem + axis_b * spread), optics)
        + sky_window_facet(normalize(stem - axis_b * spread), optics)
    );
}

const UNDER_GLINT_GAIN: f32 = 0.5;

fn underwater_reflection(view_dir: vec3<f32>, normal: vec3<f32>, column: f32, optics: WaterOptics) -> vec3<f32> {
    let ray = reflect(-view_dir, normal);
    let phase_value = schlick_phase(optics.phase_g, dot(optics.sun_direction, ray));
    let scatter = beer_lambert_in_scatter(
        optics.scattering,
        optics.absorption,
        column,
        optics.sun_illuminance,
        max(optics.ambient_illuminance, sky_downwelling(optics)),
        phase_value,
        0.0,
    );
    let depth_shade = 0.5 + 0.5 * smoothstep(-1.0, 0.2, ray.y);
    let glint = pow(max(dot(ray, optics.sun_direction), 0.0), SKY_GLOW_POWER);
    let sun = optics.sun_illuminance * (glint * SKY_GLOW_GAIN * UNDER_GLINT_GAIN);
    return scatter * depth_shade + sun * depth_shade;
}

@if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE) {
const SNELL_FAR_MARCH: f32 = 1000.0;
const SNELL_DISPERSION: f32 = 0.006;
const SNELL_CRITICAL_WIDTH: f32 = 0.02;

fn snell_window_scene(
    frag: vec4<f32>,
    world_pos: vec3<f32>,
    view_dir: vec3<f32>,
    normal: vec3<f32>,
    optics: WaterOptics,
) -> vec3<f32> {
    let t_air = snell_refract(view_dir, normal, WATER_IOR);
    if (t_air.y <= 0.0) {
        return sky_window(view_dir, normal, optics);
    }
    let ndc = position_view_to_ndc(position_world_to_view(world_pos + t_air * SNELL_FAR_MARCH));
    let uv = ndc_to_uv(ndc.xy);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return sky_window(view_dir, normal, optics);
    }
    let coord = vec4<f32>(uv * view.viewport.zw + view.viewport.xy, ndc.z, 0.0);
    if (prepass_depth(coord, 0u) > frag.z) {
        return sky_window(view_dir, normal, optics);
    }
    let ndv = max(dot(normal, view_dir), 0.0);
    let k = 1.0 - WATER_IOR * WATER_IOR * (1.0 - ndv * ndv);
    let rim = exp(-max(k, 0.0) / SNELL_CRITICAL_WIDTH);
    let radial = uv - vec2<f32>(0.5);
    let off = radial / max(length(radial), 0.05) * (SNELL_DISPERSION * rim);
    let r = textureSampleLevel(view_transmission_texture, view_transmission_sampler, uv + off * 0.85, 0.0).r;
    let g = textureSampleLevel(view_transmission_texture, view_transmission_sampler, uv, 0.0).g;
    let b = textureSampleLevel(view_transmission_texture, view_transmission_sampler, uv + off * 1.15, 0.0).b;
    return vec3<f32>(r, g, b);
}

const SSR_MAX_DISTANCE: f32 = 60.0;
const SSR_THICKNESS: f32 = 0.45;
const SSR_EDGE_FADE: f32 = 0.05;
const SSR_REFINE_STEPS: u32 = 4u;
const SSR_MAX_DOWNWARD_SLOPE: f32 = 0.05;
const SSR_HIT_BELOW_TOLERANCE: f32 = 0.05;

fn ssr_jitter(frag: vec2<f32>) -> f32 {
    let seed = fract(dot(frag, vec2<f32>(51.0, 73.0)));
    return fract(seed * 13.31);
}

fn ssr_surface_view_z(point: vec3<f32>) -> f32 {
    let ndc = position_view_to_ndc(point);
    let uv = ndc_to_uv(ndc.xy);
    let coord = vec4<f32>(uv * view.viewport.zw + view.viewport.xy, ndc.z, 0.0);
    return depth_ndc_to_view_z(prepass_depth(coord, 0u));
}

fn ssr_inside(point: vec3<f32>) -> bool {
    let uv = ndc_to_uv(position_view_to_ndc(point).xy);
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
}

fn ssr_reflection(
    frag: vec4<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
    view_dir: vec3<f32>,
    roughness: f32,
    steps: f32,
) -> vec4<f32> {
    if (steps <= 0.0) {
        return vec4<f32>(0.0);
    }
    let ray_world = reflect(-view_dir, normal);
    if (ray_world.y < -SSR_MAX_DOWNWARD_SLOPE) {
        return vec4<f32>(0.0);
    }
    let ray = normalize(direction_world_to_view(ray_world));
    if (ray.z >= 0.0) {
        return vec4<f32>(0.0);
    }
    let start = position_world_to_view(world_pos);
    let step_size = SSR_MAX_DISTANCE / steps;
    var t = ssr_jitter(frag.xy) * step_size;
    var hit_uv: vec2<f32> = vec2<f32>(-1.0);
    var hit_t: f32 = 0.0;
    let count = u32(steps);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let prev = t;
        t = t + step_size;
        let point = start + ray * t;
        if (!ssr_inside(point)) {
            break;
        }
        let surface_view_z = ssr_surface_view_z(point);
        if (point.z < surface_view_z) {
            if (surface_view_z - point.z > SSR_THICKNESS + roughness * 3.0) {
                break;
            }
            var lo = prev;
            var hi = t;
            for (var r: u32 = 0u; r < SSR_REFINE_STEPS; r = r + 1u) {
                let mid = 0.5 * (lo + hi);
                let mid_point = start + ray * mid;
                if (mid_point.z < ssr_surface_view_z(mid_point)) {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            hit_t = hi;
            hit_uv = ndc_to_uv(position_view_to_ndc(start + ray * hi).xy);
            break;
        }
    }
    if (hit_uv.x < 0.0) {
        return vec4<f32>(0.0);
    }
    let hit_world = (view.world_from_view * vec4<f32>(start + ray * hit_t, 1.0)).xyz;
    if (hit_world.y < world_pos.y - SSR_HIT_BELOW_TOLERANCE) {
        return vec4<f32>(0.0);
    }
    let edge = smoothstep(0.0, SSR_EDGE_FADE, hit_uv.x) * smoothstep(0.0, SSR_EDGE_FADE, 1.0 - hit_uv.x)
        * smoothstep(0.0, SSR_EDGE_FADE, hit_uv.y) * smoothstep(0.0, SSR_EDGE_FADE, 1.0 - hit_uv.y);
    let confidence = edge * clamp(1.0 - hit_t / SSR_MAX_DISTANCE, 0.0, 1.0);
    let color = textureSampleLevel(view_transmission_texture, view_transmission_sampler, hit_uv, 0.0).rgb;
    return vec4<f32>(color, confidence);
}
}
