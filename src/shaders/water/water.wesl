import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing};
import bevy_pbr::render::pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
import bevy_pbr::prepass::utils::prepass_depth;
import bevy_shader_kit::shaders::math::falloff::view_distance_fade;
import bevy_shader_kit::shaders::math::normal::tilt_normal;
import bevy_shader_kit::shaders::sdf::volume::volume_sample_world;
import package::shaders::water::body::{body_sdf, body_volume};
import package::shaders::water::caustics::{caustic_gain, caustic_pattern};
import package::shaders::water::coast::{coast, CoastWave, coast_surf_foam, coast_wave};
import package::shaders::water::detail::{detail, detail_foam, detail_slope};
import package::shaders::water::dye::{depth_blend, depth_tint, transmitted_tint};
import package::shaders::water::fft::fft_surface;
import package::shaders::water::flood::{flood_depth_at, flood_fade};
import package::shaders::water::foam::{
    apply_foam_roughness, blend_foam_color, body_contact_mask, crest_foam, foam_noise_mask, foam_surface_tint, foam_web, shore_edge_mask, shore_foam_lip,
};
import package::shaders::water::optics::{sky_reflectance, sky_reflection, reflection_eye, sky_window, underwater_reflection, water_internal_fresnel, water_volume_in_scatter};
import package::shaders::water::refract::{refracted_probe, refracted_uv};
import package::shaders::water::ripples::{ripple_foam_edge, ripple_slope};
import package::shaders::water::terrain::{terrain_gradient_at, terrain_height_at, terrain_spill_at};
import package::shaders::water::types::{WaterContext, water};
import package::shaders::water::wake::wake_effects;

const WATER_VIEW_FADE_RANGE: f32 = 60.0;
const WATER_COAST_SLOPE_FLOOR: f32 = 0.08;
const WATER_COAST_SLOPE_CEILING: f32 = 1.0;
const WATER_CONE_RIM_GAIN: f32 = 1.0;
const WATER_CONE_RIM_WIDTH: f32 = 0.1;
const WATER_CONE_FACET: f32 = 0.35;
const WATER_SKY_GAIN: f32 = 1.0;
const WATER_BACKFACE_FOAM: f32 = 0.2;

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
    var open_coast: bool = false;
    @if(WATER_COAST) {
        open_coast = ocean_body && terrain_spill_at(ctx.p.xz) <= water.water_height + coast.swash_reach;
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
    var coast_lap = CoastWave(vec2<f32>(0.0), 0.0, 0.0);
    var coast_feather: f32 = coast.feather_depth;
    @if(WATER_COAST) {
        let coast_ground = terrain_height_at(ctx.p.xz);
        geo_depth = max(ctx.p.y - coast_ground, 0.0);
        if (open_coast) {
            edge_fade = 1.0;
            coast_lap = coast_wave(ctx.p.xz, water.time, max(max(water.water_height - coast_ground, 0.0), flood));
            coast_feather = coast.feather_depth * clamp(length(terrain_gradient_at(ctx.p.xz)), WATER_COAST_SLOPE_FLOOR, WATER_COAST_SLOPE_CEILING);
        }
    }
    if (!ocean_body) {
        edge_fade = flood_fade(max(flood, max(water.water_height - terrain_height_at(ctx.p.xz), 0.0)));
    }

    ctx.detail = vec2<f32>(0.0);
    ctx.ripple = vec2<f32>(0.0);
    ctx.slope = vec2<f32>(0.0);
    ctx.fft_foam = 0.0;
    @if(WATER_DETAIL) {
        ctx.detail = detail_slope(ctx.p.xz, water.time, length(ctx.p - view.world_position));
        ctx.slope = ctx.detail * detail.normal_gain;
    }
    @if(WATER_FFT) {
        let fft_s = fft_surface(in.uv, water.time);
        ctx.detail = ctx.detail * fft_s.w;
        ctx.slope = ctx.slope + fft_s.xy;
        ctx.fft_foam = fft_s.z;
    }
    @if(WATER_RIPPLES) {
        ctx.ripple = ripple_slope(ctx.p.xz, water.time);
        ctx.slope = ctx.slope + ctx.ripple * water.ripple_normal;
    }
    let wake = wake_effects(ctx.p.xz, water.time);
    ctx.slope = ctx.slope + wake.yz;
    @if(WATER_COAST) {
        ctx.slope = ctx.slope + coast_lap.slope;
    }
    let swell_tilt = length(pbr_input.N.xz);
    let swell_normal = pbr_input.N;
    let facing_slope = select(-ctx.slope, ctx.slope, front);
    pbr_input.N = tilt_normal(pbr_input.N, facing_slope);

    ctx.depth = water.optics.max_depth;
    var bed_column: f32 = water.optics.max_depth;
    @if(DEPTH_PREPASS) {
        let surface_view_z = depth_ndc_to_view_z(in.position.z);
        @if(WATER_REFRACT) {
            var refraction_strength: f32 = water.refraction * edge_fade;
            @if(WATER_COAST) {
                refraction_strength = refraction_strength * smoothstep(0.0, coast_feather, geo_depth);
            }
            let probe = refracted_probe(in.position, refracted_uv(ctx.slope, refraction_strength, surface_view_z));
            var behind_view_z = depth_ndc_to_view_z(prepass_depth(probe, 0u));
            if (surface_view_z < behind_view_z) {
                behind_view_z = depth_ndc_to_view_z(prepass_depth(in.position, 0u));
            }
            bed_column = clamp(surface_view_z - behind_view_z, 0.0, water.optics.max_depth);
        }
        @if(!WATER_REFRACT) {
            let behind_view_z = depth_ndc_to_view_z(prepass_depth(in.position, 0u));
            bed_column = clamp(surface_view_z - behind_view_z, 0.0, water.optics.max_depth);
        }
        ctx.depth = select(max(-surface_view_z, 0.0), bed_column, front);
    }
    @if(WATER_COAST) {
        edge_fade = edge_fade * smoothstep(0.0, coast_feather, geo_depth);
    }
    var body_distance: f32 = 1.0e6;
    @if(WATER_BODY_FOAM) {
        body_distance = volume_sample_world(body_volume, body_sdf, ctx.p);
    }
    var tir: f32 = 0.0;
    var cone_rim: f32 = 0.0;
    var cone_shimmer: f32 = 0.0;
    if (!front) {
        let ndv = max(dot(swell_normal, pbr_input.V), 0.0);
        let eta = pbr_input.material.ior;
        let k = 1.0 - eta * eta * (1.0 - ndv * ndv);
        let near_critical = exp(-max(k, 0.0) / WATER_CONE_RIM_WIDTH);
        cone_rim = 4.0 * near_critical * (1.0 - near_critical);
        if (k > 0.0) {
            tir = water_internal_fresnel(ndv, sqrt(k));
            pbr_input.material.ior = 1.0 / eta;
        } else {
            tir = 1.0;
        }
        let facet_ndv = max(dot(tilt_normal(swell_normal, facing_slope * WATER_CONE_FACET), pbr_input.V), 0.0);
        let facet_k = 1.0 - eta * eta * (1.0 - facet_ndv * facet_ndv);
        let facet_tir = select(1.0, water_internal_fresnel(facet_ndv, sqrt(max(facet_k, 0.0))), facet_k > 0.0);
        cone_shimmer = facet_tir - tir;
    }
    pbr_input.material.thickness = select(mix(0.25, 0.05, tir) * edge_fade, min(ctx.depth * 0.25, 0.35) * edge_fade, front);

    ctx.blend = 0.0;
    ctx.tint = 0.0;
    ctx.foam = 0.0;
    var dye_veil: vec3<f32> = vec3<f32>(1.0);
    var caustic_veil: f32 = 0.0;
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
    @if(WATER_COAST) {
        let gloss_fade = smoothstep(0.0, 0.04, min(bed_column, geo_depth));
        pbr_input.material.perceptual_roughness = clamp(pbr_input.material.perceptual_roughness + 0.25 * (1.0 - gloss_fade), 0.0, 1.0);
    }

    @if(WATER_FOAM) {
        var shore_edge = shore_edge_mask(bed_column, water.foam_width);
        @if(WATER_COAST) {
            shore_edge = shore_edge * shore_foam_lip(min(bed_column, geo_depth));
        }
        ctx.edge = max(shore_edge, ripple_foam_edge(length(ctx.ripple), water.ripple_foam));
        @if(WATER_FFT) {
            ctx.edge = max(ctx.edge, ctx.fft_foam);
        }
        ctx.edge = max(ctx.edge, wake.w);
        @if(WATER_DETAIL) {
            ctx.edge = max(ctx.edge, detail_foam(ctx.detail));
        }
        ctx.edge = max(ctx.edge, crest_foam(swell_tilt));
        @if(WATER_BODY_FOAM) {
            ctx.edge = max(ctx.edge, body_contact_mask(body_distance));
        }
        ctx.pattern = foam_web(ctx.p.xz, water.time);
        @if(WATER_COAST) {
            if (open_coast) {
                ctx.edge = max(ctx.edge, coast_surf_foam(coast_lap, ctx.p.xz, ctx.pattern));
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
            caustic_veil = caustic_gain(caustic_pattern(ctx.p.xz, water.time), ctx.blend);
        }
    }

    out.color = apply_pbr_lighting(pbr_input);

    if (front) {
        out.color = vec4<f32>(out.color.rgb * dye_veil * (1.0 + caustic_veil), out.color.a);
    }

    if (!front) {
        let extinction = water.optics.scattering + water.optics.absorption;
        let window = sky_window(pbr_input.V, pbr_input.N, water.optics) * exp(-extinction * ctx.depth);
        let net = caustic_gain(caustic_pattern(ctx.p.xz, water.time), ctx.blend);
        let haze_column = water.optics.max_depth;
        let mirror = underwater_reflection(pbr_input.V, pbr_input.N, haze_column, water.optics) * (1.0 + net);
        let facet_cone = clamp(tir + cone_shimmer, 0.0, 1.0);
        let through = mix(window, mirror, facet_cone) + water.optics.sky_horizon * cone_rim * WATER_CONE_RIM_GAIN;
        out.color = vec4<f32>(mix(out.color.rgb, through, edge_fade), edge_fade);
    }

    if (front) {
        let sky = sky_reflection(reflection_eye(view.world_position, ctx.p, pbr_input.V, water.reflection_sphere, water.reflection_sphere_on), pbr_input.N, water.optics);
        let mirror = sky * WATER_SKY_GAIN;
        let mirror_weight = sky_reflectance(pbr_input.N, pbr_input.V) * edge_fade * (1.0 - ctx.foam);
        out.color = vec4<f32>(mix(out.color.rgb, mirror, mirror_weight), out.color.a);
    }

    @if(WATER_OPTICS) {
        if (front) {
            let in_scatter = water_volume_in_scatter(pbr_input.V, pbr_input.N, ctx.depth, water.optics);
            out.color = vec4<f32>(out.color.rgb + in_scatter * edge_fade, out.color.a);
        }
    }

    @if(WATER_FOAM) {
        var foam_tint = foam_surface_tint(pbr_input.N);
        if (!front) {
            foam_tint = water.optics.ambient_illuminance + min(water.optics.sun_illuminance, vec3<f32>(1.0)) * 0.5;
        }
        if (ctx.foam > 0.0) {
            out.color = vec4<f32>(blend_foam_color(out.color.rgb, foam_tint, ctx.foam), max(out.color.a, ctx.foam));
        }
    }

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
