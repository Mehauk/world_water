import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing};
import bevy_pbr::render::pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
import bevy_pbr::render::view_transformations::{depth_ndc_to_view_z, frag_coord_to_uv};
import bevy_pbr::prepass::utils::prepass_depth;
import bevy_shader_kit::shaders::math::falloff::view_distance_fade;
import bevy_shader_kit::shaders::math::normal::tilt_normal;
import package::shaders::water::body::{body_hull_distance, obstacle_hull_distance};
import package::shaders::water::caustics::{caustic_gain, caustic_pattern, seabed_caustics};
import package::shaders::water::coast::{
    coast, coast_backwash_foam, coast_cliff_foam, coast_no_wave, coast_surf_foam, coast_surge,
    coast_vert_damp, coast_wave,
};
import package::shaders::water::detail::{detail, detail_field, detail_footprint};
import package::shaders::water::dye::{depth_blend, depth_tint, dye, transmitted_tint};
import package::shaders::water::fft::fft_surface;
import package::shaders::water::flood::{flood_depth_at, flood_fade};
import package::shaders::water::foam_grid::foam_advected_at;
import package::shaders::water::foam::{
    apply_foam_roughness, blend_foam_color, body_contact_mask, crest_foam, foam_noise_mask, foam_surface_tint, foam_web, shore_edge_mask, shore_foam_lip,
};
import package::shaders::water::lean_frame::{lean_eigen, lean_perceptual_roughness};
import package::shaders::water::material_data::{WaterBodyMaterial, water_body_material, water_body_reflection_enabled, water_body_reflection_sphere};
import package::shaders::water::optics::{finite_radiance, sky_reflectance, sky_reflection, reflection_eye, sky_window, snell_window_scene, ssr_reflection, underwater_reflection, water_internal_fresnel, water_volume_in_scatter};
import package::shaders::water::refract::{bed_world_position, refracted_probe, refracted_scene, refracted_uv, uv_offset};
import package::shaders::water::ripples::{ripple_foam_edge, ripple_slope};
import package::shaders::water::swe_grid::swe_foam_at;
import package::shaders::water::terrain::{terrain_gradient_at, terrain_height_at, terrain_spill_at};
import package::shaders::water::types::{WaterContext, water};
import package::shaders::water::vt::{vt_bound_body_id, vt_bound_flow, vt_bound_height, vt_live};
import package::shaders::water::wake::wake_effects;
import package::shaders::water::wave_grid::wave_grid_slope;

const WATER_VIEW_FADE_RANGE: f32 = 60.0;
const WATER_COAST_SLOPE_FLOOR: f32 = 0.08;
const WATER_COAST_SLOPE_CEILING: f32 = 1.0;
const WATER_EDGE_COVERAGE: f32 = 0.08;
const WATER_CONE_RIM_GAIN: f32 = 1.0;
const WATER_CONE_RIM_WIDTH: f32 = 0.1;
const WATER_SKY_GAIN: f32 = 1.0;
const WATER_BACKFACE_FOAM: f32 = 0.2;
const WATER_SSS_GAIN: f32 = 0.5;
const WATER_MIRROR_SSR_FLOOR: f32 = 0.01;
const FOAM_TRAIL_LACE_FLOOR: f32 = 0.45;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var out: FragmentOutput;
    var pbr_input = pbr_input_from_standard_material(in, front);
    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color,
    );

    var ctx: WaterContext;
    ctx.p = pbr_input.world_position.xyz;
    let flood = flood_depth_at(ctx.p.xz);
    let ocean_body = water.ocean_body > 0.5;
    let body_id = vt_bound_body_id(water.body_id, ctx.p.xz);
    let body_material = water_body_material(body_id);
    let ocean_waves = select(0.0, 1.0, body_id == 0u);
    var surface_level = water.water_height;
    if (!ocean_body && vt_live(ctx.p.xz)) {
        surface_level = water.water_height + (vt_bound_height(ctx.p.xz) - water.body_level);
    }
    var open_coast: bool = false;
    @if(WATER_COAST) {
        open_coast = ocean_body && terrain_spill_at(ctx.p.xz) <= surface_level + coast.swash_reach;
        if (ocean_body && !open_coast && flood <= 0.0) {
            discard;
        }
    }
    @if(!WATER_COAST) {
        if (ocean_body && flood <= 0.0) {
            discard;
        }
    }
    ctx.view_fade = view_distance_fade(ctx.p, view.world_position, WATER_VIEW_FADE_RANGE);

    var geo_depth: f32 = water.optics.max_depth;
    var edge_fade: f32 = flood_fade(flood);
    var coast_lap = coast_no_wave();
    var coast_feather: f32 = coast.feather_depth;
    var wake_damp: f32 = 1.0;
    @if(WATER_COAST) {
        let coast_ground = terrain_height_at(ctx.p.xz);
        let coast_depth = max(max(surface_level - coast_ground, 0.0), flood);
        geo_depth = max(ctx.p.y - coast_ground, 0.0);
        if (open_coast) {
            edge_fade = 1.0;
            coast_lap = coast_wave(ctx.p.xz, water.time, coast_depth);
            coast_feather = coast.feather_depth * clamp(length(terrain_gradient_at(ctx.p.xz)), WATER_COAST_SLOPE_FLOOR, WATER_COAST_SLOPE_CEILING);
        }
        wake_damp = min(coast_surge(coast_vert_damp(coast_depth), coast_lap), 1.0);
    }
    if (!ocean_body) {
        edge_fade = flood_fade(max(flood, max(surface_level - terrain_height_at(ctx.p.xz), 0.0)));
    }
    if (edge_fade <= WATER_EDGE_COVERAGE) {
        discard;
    }

    ctx.detail = vec2<f32>(0.0);
    ctx.ripple = vec2<f32>(0.0);
    ctx.slope = vec2<f32>(0.0);
    ctx.fft_foam = 0.0;
    var lean_cov: vec3<f32> = vec3<f32>(0.0);
    @if(WATER_DETAIL) {
        let focal_px = view.viewport.w * 0.5 * view.clip_from_world[1][1];
        let footprint = detail_footprint(ctx.p, pbr_input.N, view.world_position, focal_px);
        let field = detail_field(ctx.p.xz, water.time, footprint, vt_bound_flow(ctx.p.xz));
        ctx.detail = field.slope;
        ctx.slope = ctx.detail * detail.normal_gain;
        lean_cov = field.cov;
    }
    @if(WATER_FFT) {
        let fft_s = fft_surface(ctx.p.xz, water.time);
        ctx.detail = ctx.detail * fft_s.w;
        ctx.slope = ctx.slope + fft_s.xy * body_material.waves.fft;
        ctx.fft_foam = fft_s.z * body_material.waves.fft;
    }
    @if(WATER_RIPPLES) {
        ctx.ripple = ripple_slope(ctx.p.xz, water.time);
        ctx.slope = ctx.slope + ctx.ripple * water.ripple_normal;
    }
    var wake = vec4<f32>(0.0);
    if (ocean_waves > 0.0) {
        ctx.slope = ctx.slope + wave_grid_slope(ctx.p.xz);
        wake = wake_effects(ctx.p.xz, water.time);
        ctx.slope = ctx.slope + wake.yz * wake_damp;
    }
    @if(WATER_COAST) {
        ctx.slope = ctx.slope + coast_lap.slope;
    }
    let swell_tilt = length(pbr_input.N.xz);
    let facing_slope = select(-ctx.slope, ctx.slope, front);
    pbr_input.N = tilt_normal(pbr_input.N, facing_slope);
    if (front) {
        let ndv = dot(pbr_input.N, pbr_input.V);
        if (ndv < 0.02) {
            pbr_input.N = normalize(pbr_input.N + (0.02 - ndv) * pbr_input.V);
        }
    }

    ctx.depth = water.optics.max_depth;
    var optical_depth: f32 = water.optics.max_depth;
    var vertical_depth: f32 = water.optics.max_depth;
    var bed_world: vec3<f32> = ctx.p;
    var bed_uv: vec2<f32> = frag_coord_to_uv(in.position.xy);
    var bed_disp: vec2<f32> = vec2<f32>(0.0);
    @if(DEPTH_PREPASS) {
        let surface_view_z = depth_ndc_to_view_z(in.position.z);
        var probe = in.position;
        @if(WATER_REFRACT) {
            var refraction_strength: f32 = water.refraction * edge_fade;
            @if(WATER_COAST) {
                refraction_strength = refraction_strength * smoothstep(0.0, coast_feather, geo_depth);
            }
            let disp = refracted_uv(ctx.slope, refraction_strength, surface_view_z);
            bed_disp = uv_offset(disp);
            probe = refracted_probe(in.position, disp);
        }
        var bed_ndc = prepass_depth(probe, 0u);
        var behind_view_z = depth_ndc_to_view_z(bed_ndc);
        if (surface_view_z < behind_view_z) {
            probe = in.position;
            bed_disp = vec2<f32>(0.0);
            bed_ndc = prepass_depth(in.position, 0u);
            behind_view_z = depth_ndc_to_view_z(bed_ndc);
        }
        if (bed_ndc <= 1.0e-5) {
            bed_world = ctx.p + normalize(ctx.p - view.world_position) * water.optics.max_depth;
        } else {
            bed_world = bed_world_position(probe, bed_ndc);
        }
        optical_depth = clamp(distance(ctx.p, bed_world), 0.0, water.optics.max_depth);
        vertical_depth = clamp(min(ctx.p.y - bed_world.y, geo_depth), 0.0, water.optics.max_depth);
        ctx.depth = select(max(-surface_view_z, 0.0), optical_depth, front);
    }
    @if(WATER_COAST) {
        edge_fade = edge_fade * smoothstep(0.0, coast_feather, geo_depth);
    }
    if (edge_fade <= WATER_EDGE_COVERAGE) {
        discard;
    }
    var body_distance: f32 = 1.0e6;
    var obstacle_distance: f32 = 1.0e6;
    @if(WATER_BODY_FOAM) {
        if (ocean_waves > 0.5) {
            body_distance = body_hull_distance(ctx.p);
        }
    }
    @if(WATER_OBSTACLE_FOAM) {
        obstacle_distance = obstacle_hull_distance(ctx.p);
        body_distance = min(body_distance, obstacle_distance);
    }
    var tir: f32 = 0.0;
    var cone_rim: f32 = 0.0;
    if (!front) {
        let ndv = max(dot(pbr_input.N, pbr_input.V), 0.0);
        let eta = pbr_input.material.ior;
        let k = 1.0 - eta * eta * (1.0 - ndv * ndv);
        let near_critical = exp(-max(k, 0.0) / WATER_CONE_RIM_WIDTH);
        cone_rim = 4.0 * near_critical * (1.0 - near_critical);
        tir = water_internal_fresnel(ndv, sqrt(max(k, 0.0)), eta);
        if (k > 0.0) {
            pbr_input.material.ior = 1.0 / eta;
        }
    }
    pbr_input.material.thickness = select(mix(0.25, 0.05, tir) * edge_fade, min(ctx.depth * 0.25, 0.35) * edge_fade, front);

    var seabed: vec3<f32> = vec3<f32>(0.0);
    @if(VIEW_TRANSMISSION_TEXTURE) {
        if (front) {
            seabed = refracted_scene(bed_uv, bed_disp);
        }
    }

    ctx.blend = 0.0;
    ctx.tint = 0.0;
    ctx.foam = 0.0;
    var dye_veil: vec3<f32> = vec3<f32>(1.0);
    var caustic_veil: vec3<f32> = vec3<f32>(0.0);
    @if(WATER_DYE || WATER_CAUSTICS) {
        ctx.blend = depth_blend(ctx.depth);
    }
    @if(WATER_DYE) {
        if (front) {
            ctx.tint = depth_tint(ctx.blend);
            dye_veil = mix(vec3<f32>(1.0), transmitted_tint(ctx.blend, ctx.tint), edge_fade);
        }
    }
    pbr_input.material.reflectance = pbr_input.material.reflectance * edge_fade;
    @if(WATER_DETAIL) {
        let lean = lean_eigen(lean_cov);
        pbr_input.material.perceptual_roughness = clamp(pbr_input.material.perceptual_roughness + lean_perceptual_roughness(lean, detail.lean_gain), 0.0, 1.0);
    }
    @if(WATER_COAST) {
        let gloss_fade = smoothstep(0.0, 0.04, vertical_depth);
        pbr_input.material.perceptual_roughness = clamp(pbr_input.material.perceptual_roughness + 0.25 * (1.0 - gloss_fade), 0.0, 1.0);
    }

    @if(WATER_FOAM) {
        var shore_edge = shore_edge_mask(vertical_depth, water.foam_width);
        @if(WATER_COAST) {
            shore_edge = shore_edge * shore_foam_lip(vertical_depth);
        }
        ctx.edge = max(shore_edge, ripple_foam_edge(length(ctx.ripple), water.ripple_foam));
        @if(WATER_FFT) {
            ctx.edge = max(ctx.edge, ctx.fft_foam);
        }
        ctx.edge = max(ctx.edge, wake.w * ocean_waves);
        ctx.edge = max(ctx.edge, swe_foam_at(ctx.p.xz));
        ctx.edge = max(ctx.edge, crest_foam(swell_tilt));
        @if(WATER_BODY_FOAM) {
            ctx.edge = max(ctx.edge, body_contact_mask(body_distance));
        }
        @if(WATER_OBSTACLE_FOAM) {
            ctx.edge = max(ctx.edge, body_contact_mask(obstacle_distance));
        }
        ctx.pattern = 0.0;
        if (ctx.view_fade > 0.0) {
            let advected = foam_advected_at(ctx.p.xz) * ocean_waves;
            var lace = ctx.edge > 0.0 || advected > 0.0;
            @if(WATER_COAST) {
                lace = lace || open_coast;
            }
            if (lace) {
                ctx.pattern = foam_web(ctx.p.xz, water.time);
            }
            ctx.edge = max(ctx.edge, advected * mix(FOAM_TRAIL_LACE_FLOOR, 1.0, ctx.pattern));
        }
        @if(WATER_COAST) {
            if (open_coast) {
                ctx.edge = max(ctx.edge, coast_surf_foam(coast_lap, ctx.p.xz, ctx.pattern));
                ctx.edge = max(ctx.edge, coast_backwash_foam(coast_lap, ctx.p.xz));
                ctx.edge = max(ctx.edge, coast_cliff_foam(coast_lap, ctx.p.xz));
            }
        }
        ctx.edge = ctx.edge * edge_fade;
        ctx.foam = foam_noise_mask(ctx.edge, ctx.pattern, water.foam_strength, ctx.view_fade);
        if (!front) {
            ctx.foam = ctx.foam * WATER_BACKFACE_FOAM;
        }
        if (ctx.foam > 0.0) {
            pbr_input.material.perceptual_roughness = apply_foam_roughness(pbr_input.material.perceptual_roughness, ctx.foam);
        }
    }

    if (!front) {
        pbr_input.material.base_color = vec4<f32>(
            pbr_input.material.base_color.rgb * ((1.0 - tir) * edge_fade + (1.0 - edge_fade)),
            pbr_input.material.base_color.a,
        );
        pbr_input.material.reflectance = mix(pbr_input.material.reflectance, vec3<f32>(1.0), tir);
        pbr_input.material.flags = pbr_input.material.flags & ~STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
    }

    @if(WATER_CAUSTICS) {
        if (front) {
            caustic_veil = seabed_caustics(bed_world.xz, vertical_depth, optical_depth, seabed, water.time, water.optics);
        }
    }

    if (front) {
        pbr_input.material.base_color = vec4<f32>(0.0, 0.0, 0.0, pbr_input.material.base_color.a);
        pbr_input.material.specular_transmission = 0.0;
    }

    out.color = apply_pbr_lighting(pbr_input);
    out.color = vec4<f32>(finite_radiance(out.color.rgb), out.color.a);

    var under_term: vec3<f32> = vec3<f32>(0.0);
    if (front) {
        let extinction = water.optics.scattering + water.optics.absorption;
        under_term = seabed * dye_veil * (vec3<f32>(1.0) + caustic_veil) * exp(-extinction * optical_depth);
    }

    if (!front) {
        let net = caustic_gain(caustic_pattern(ctx.p.xz, water.time), ctx.blend);
        var window = sky_window(pbr_input.V, pbr_input.N, water.optics);
        var mirror = underwater_reflection(pbr_input.V, pbr_input.N, water.optics.max_depth, water.optics) * (1.0 + net);
        @if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE) {
            window = snell_window_scene(in.position, ctx.p, pbr_input.V, pbr_input.N, water.optics);
            if (tir > WATER_MIRROR_SSR_FLOOR) {
                let ssr = ssr_reflection(in.position, ctx.p, pbr_input.N, pbr_input.V, pbr_input.material.perceptual_roughness, water.ssr_steps);
                mirror = mix(mirror, ssr.rgb, ssr.a);
            }
        }
        let through = mix(window, mirror, tir) + water.optics.sky_horizon * cone_rim * WATER_CONE_RIM_GAIN;
        out.color = vec4<f32>(mix(out.color.rgb, through, edge_fade), edge_fade);
    }

    @if(WATER_OPTICS) {
        if (front) {
            let in_scatter = water_volume_in_scatter(pbr_input.V, pbr_input.N, optical_depth, water.optics);
            under_term = under_term + in_scatter * edge_fade;
        }
    }

    @if(WATER_OPTICS) {
        if (front) {
            let crest_height = max(ctx.p.y - surface_level, 0.0);
            let crest_thickness = smoothstep(0.0, 0.65, crest_height) * (0.4 + 0.6 * clamp(swell_tilt * 2.5, 0.0, 1.0));
            let sss_dir = normalize(water.optics.sun_direction + pbr_input.N * 0.45);
            let forward_sss = pow(max(dot(-pbr_input.V, sss_dir), 0.0), 4.0);
            under_term = under_term + (forward_sss * water.optics.sun_illuminance + water.optics.ambient_illuminance * 0.35) * crest_thickness * dye.shallow * WATER_SSS_GAIN;
        }
    }

    if (front) {
        let eye = reflection_eye(view.world_position, ctx.p, pbr_input.V, water_body_reflection_sphere(body_material, water.reflection_sphere), water_body_reflection_enabled(body_material, water.reflection_sphere_on));
        let sky = sky_reflection(eye, pbr_input.N, water.optics);
        var mirror = sky * WATER_SKY_GAIN;
        let mirror_weight = sky_reflectance(pbr_input.N, pbr_input.V) * edge_fade * (1.0 - ctx.foam);
        @if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE) {
            if (mirror_weight > WATER_MIRROR_SSR_FLOOR) {
                let ssr = ssr_reflection(in.position, ctx.p, pbr_input.N, pbr_input.V, pbr_input.material.perceptual_roughness, water.ssr_steps);
                mirror = mix(mirror, ssr.rgb, ssr.a);
            }
        }
        out.color = vec4<f32>(out.color.rgb + mirror_weight * mirror + (1.0 - mirror_weight) * under_term, out.color.a);
    }

    @if(WATER_FOAM) {
        var foam_tint = foam_surface_tint(pbr_input.N);
        if (!front) {
            foam_tint = water.optics.ambient_illuminance + water.optics.sun_illuminance * 0.5;
        }
        if (ctx.foam > 0.0) {
            out.color = vec4<f32>(blend_foam_color(out.color.rgb, foam_tint, ctx.foam), max(out.color.a, ctx.foam));
        }
    }

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
