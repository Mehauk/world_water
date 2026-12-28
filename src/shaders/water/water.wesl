import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing};
import bevy_pbr::render::pbr_types::STANDARD_MATERIAL_FLAGS_FOG_ENABLED_BIT;
import bevy_pbr::render::view_transformations::{depth_ndc_to_view_z, frag_coord_to_uv};
import bevy_pbr::prepass::utils::prepass_depth;
import bevy_shader_kit::shaders::math::normal::tilt_normal;
import bevy_shader_kit::shaders::noise::value2d::value_noise_2d;
import bevy_shader_kit::shaders::sdf::volume::volume_sample_world;
import package::shaders::water::body::{body_sdf, body_volume};
import package::shaders::water::caustics::{caustic_gain, caustic_pattern, seabed_caustics};
import package::shaders::water::coast::{
    coast, coast_cliff_foam, coast_no_wave, coast_surf_foam, coast_wave,
};
import package::shaders::water::detail::{detail, detail_foam, detail_glint_slope, detail_slope};
import package::shaders::water::dye::{depth_blend, depth_tint, dye, transmitted_tint};
import package::shaders::water::fft::fft_surface;
import package::shaders::water::flood::{flood_depth_at, flood_fade};
import package::shaders::water::foam_advect::advected_foam_at;
import package::shaders::water::foam::{
    apply_foam_roughness, blend_foam_color, body_contact_mask, crest_foam, foam_lace, foam_normal_bump, foam_surface_mask, foam_subsurface, foam_sun_shade, foam_veil_mix, foam_veil_tint, river_edge_mask, sea_foam_flow, shore_edge_mask, shore_foam_lip,
};
import package::shaders::water::obstacle::obstacle_at;
import package::shaders::water::obstacle_math::{breaking_proxy, deflect_flow, rock_foam_edge, rock_pillow_slope, rock_wake_foam, waterfall_spray_widen, waterfall_thickness};
import package::shaders::water::optics::{finite_radiance, sky_reflectance, sky_reflection, reflection_eye, sky_window, snell_window_scene, ssr_reflection, sun_glint, sun_glint_align, underwater_reflection, water_internal_fresnel_rough, water_volume_in_scatter};
import package::shaders::water::refract::{bed_world_position, refracted_probe, refracted_scene, refracted_uv, uv_offset};
import package::shaders::water::ripples::{ripple_foam_edge, ripple_slope};
import package::shaders::water::terrain::{terrain_gradient_at, terrain_height_at, terrain_spill_at};
import package::shaders::water::types::{WaterContext, water};
import package::shaders::water::wake::wake_effects;
import package::shaders::water::waterfall::{boil_froth, cascade_amount, curtain_foam};

const WATER_COAST_SLOPE_FLOOR: f32 = 0.08;
const WATER_COAST_SLOPE_CEILING: f32 = 1.0;
const WATER_CONE_RIM_GAIN: f32 = 1.0;
const WATER_CONE_RIM_WIDTH: f32 = 0.15;
const WATER_SKY_GAIN: f32 = 1.1;
const WATER_BACKFACE_FOAM: f32 = 0.2;
const WATER_SSS_GAIN: f32 = 0.5;
const WATER_GLINT_GATE: f32 = 0.5;
const WATER_BREAK_GRAD_NEAR: f32 = 0.6;
const WATER_BREAK_GRAD_FAR: f32 = 2.0;
const WATER_BREAK_SWELL_NEAR: f32 = 0.02;
const WATER_BREAK_SWELL_FAR: f32 = 0.25;
const FRONT_NORMAL_MIN_FACING: f32 = 0.02;
const BED_DEPTH_NDC_SKY: f32 = 1.0e-5;
const WATER_MIRROR_SSR_FLOOR: f32 = 0.01;
const WATER_FFT_FOAM_FADE_NEAR: f32 = 0.1;
const WATER_FFT_FOAM_FADE_FAR: f32 = 0.4;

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

    var geo_depth: f32 = water.optics.max_depth;
    var edge_fade: f32 = flood_fade(flood);
    var coast_lap = coast_no_wave();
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
    var chute = vec2<f32>(0.0);
    @if(VERTEX_UVS_B) {
        if (!ocean_body) {
            chute = in.uv_b;
        }
    }
    var profile = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    @if(VERTEX_COLORS) {
        profile = in.color;
    }
    var follows = false;
    if (!ocean_body && water.body_follows_mesh > 0.5) {
        follows = true;
        edge_fade = edge_fade * smoothstep(0.0, 0.12, 1.0 - abs(chute.x * 2.0 - 1.0));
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
    var rock = vec4<f32>(1.0e5, 1.0, 0.0, 0.0);
    @if(WATER_ROCKS) {
        rock = obstacle_at(ctx.p.xz);
        ctx.slope = ctx.slope + rock_pillow_slope(rock, detail.drift);
    }
    let swell_tilt = length(pbr_input.N.xz);
    let facing_slope = select(-ctx.slope, ctx.slope, front);
    pbr_input.N = tilt_normal(pbr_input.N, facing_slope);
    if (front) {
        let ndv = dot(pbr_input.N, pbr_input.V);
        if (ndv < FRONT_NORMAL_MIN_FACING) {
            pbr_input.N = normalize(pbr_input.N + (FRONT_NORMAL_MIN_FACING - ndv) * pbr_input.V);
        }
    }

    let glint_footprint = max(length(fwidth(ctx.p.xz)), 0.01);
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
        bed_uv = frag_coord_to_uv(probe.xy);
        if (bed_ndc <= BED_DEPTH_NDC_SKY) {
            bed_world = ctx.p + normalize(ctx.p - view.world_position) * water.optics.max_depth;
        } else {
            bed_world = bed_world_position(probe, bed_ndc);
        }
        optical_depth = clamp(distance(ctx.p, bed_world), 0.0, water.optics.max_depth);
        vertical_depth = clamp(min(ctx.p.y - bed_world.y, geo_depth), 0.0, water.optics.max_depth);
        ctx.depth = optical_depth;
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
    if (!front) {
        let ndv_wave = max(dot(pbr_input.N, pbr_input.V), 0.0);
        let ndv = mix(ndv_wave, abs(dot(vec3<f32>(0.0, 1.0, 0.0), pbr_input.V)), 0.8);
        let eta = pbr_input.material.ior;
        let k = 1.0 - eta * eta * (1.0 - ndv * ndv);
        let near_critical = exp(-max(k, 0.0) / WATER_CONE_RIM_WIDTH);
        cone_rim = 4.0 * near_critical * (1.0 - near_critical);
        tir = water_internal_fresnel_rough(ndv, eta);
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
    ctx.veil = 0.0;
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
    @if(WATER_ROCKS) {
        pbr_input.material.base_color.a = pbr_input.material.base_color.a * waterfall_thickness(rock, 1.0);
    }
    @if(WATER_COAST) {
        let gloss_fade = smoothstep(0.0, 0.04, vertical_depth);
        pbr_input.material.perceptual_roughness = clamp(pbr_input.material.perceptual_roughness + 0.25 * (1.0 - gloss_fade), 0.0, 1.0);
    }

    @if(WATER_FOAM) {
        let foam_flow = sea_foam_flow(detail.drift);
        let pixel_footprint = max(length(fwidth(ctx.p.xz)), 0.01);
        let bed_break = smoothstep(WATER_BREAK_GRAD_NEAR, WATER_BREAK_GRAD_FAR, fwidth(optical_depth));
        var shore_edge = shore_edge_mask(vertical_depth, water.foam_width);
        @if(WATER_COAST) {
            shore_edge = shore_edge * shore_foam_lip(vertical_depth);
        }
        ctx.shore_edge = shore_edge;
        ctx.crest_edge = ripple_foam_edge(length(ctx.ripple), water.ripple_foam);
        @if(WATER_DETAIL) {
            ctx.crest_edge = max(ctx.crest_edge, detail_foam(ctx.detail));
        }
        ctx.crest_edge = max(ctx.crest_edge, crest_foam(swell_tilt));
        @if(WATER_FFT) {
            ctx.crest_edge = max(ctx.crest_edge, ctx.fft_foam * (1.0 - smoothstep(WATER_FFT_FOAM_FADE_NEAR, WATER_FFT_FOAM_FADE_FAR, pixel_footprint)));
        }
        ctx.obstacle_edge = wake.w;
        @if(WATER_BODY_FOAM) {
            ctx.obstacle_edge = max(ctx.obstacle_edge, body_contact_mask(body_distance));
        }
        @if(WATER_ROCKS) {
            let rock_crest = breaking_proxy(length(ctx.slope), profile.z, ocean_body);
            ctx.obstacle_edge = max(ctx.obstacle_edge, rock_foam_edge(rock, rock_crest, ctx.p.y));
            ctx.obstacle_edge = max(ctx.obstacle_edge, rock_wake_foam(rock, foam_flow, ctx.p.y, rock_crest));
        }
        ctx.river_edge = 0.0;
        if (!ocean_body) {
            ctx.river_edge = river_edge_mask(length(foam_flow));
        }
        ctx.advected_foam = 0.0;
        var advected_aeration: f32 = 0.0;
        @if(WATER_FOAM_ADVECT) {
            let advected = advected_foam_at(ctx.p.xz);
            ctx.advected_foam = advected.x;
            advected_aeration = advected.y;
        }
        ctx.pattern = 0.0;
        var foam_any = ctx.shore_edge > 0.0 || ctx.crest_edge > 0.0 || ctx.river_edge > 0.0 || ctx.obstacle_edge > 0.0 || ctx.advected_foam > 0.0 || bed_break > 0.0;
        @if(WATER_COAST) {
            foam_any = foam_any || open_coast;
        }
        if (foam_any) {
            ctx.pattern = foam_lace(ctx.p.xz, foam_flow, water.time, pixel_footprint);
        }
        if (bed_break > 0.0) {
            let swell_gate = 0.45 + 0.55 * smoothstep(WATER_BREAK_SWELL_NEAR, WATER_BREAK_SWELL_FAR, swell_tilt);
            ctx.obstacle_edge = max(ctx.obstacle_edge, bed_break * swell_gate * (0.55 + 0.45 * ctx.pattern));
        }
        @if(WATER_COAST) {
            if (open_coast) {
                ctx.shore_edge = max(ctx.shore_edge, coast_surf_foam(coast_lap, ctx.p.xz, ctx.pattern, vertical_depth));
                ctx.shore_edge = max(ctx.shore_edge, coast_cliff_foam(coast_lap, ctx.p.xz));
            }
        }
        if (ctx.shore_edge > 0.0) {
            let tear_field = value_noise_2d(ctx.p.xz * 0.22 + vec2<f32>(water.time * 0.01, 0.0));
            ctx.shore_edge = ctx.shore_edge * (0.25 + 0.75 * smoothstep(0.3, 0.8, tear_field));
        }
        let foam_core = clamp(max(max(ctx.shore_edge, ctx.crest_edge), max(ctx.river_edge, ctx.advected_foam)), 0.0, 1.0) * edge_fade;
        let foam_edge = clamp(max(foam_core, ctx.obstacle_edge), 0.0, 1.0);
        ctx.foam = foam_surface_mask(foam_edge, ctx.pattern, water.foam_strength);
        ctx.veil = foam_subsurface(ctx.p.xz, foam_flow, water.time) * foam_edge;
        ctx.veil = clamp(max(ctx.veil, advected_aeration), 0.0, 1.0);
        if (!front) {
            ctx.foam = ctx.foam * WATER_BACKFACE_FOAM;
            ctx.veil = ctx.veil * WATER_BACKFACE_FOAM;
        }
        if (follows) {
            let cascade = cascade_amount(profile.y);
            let aeration = max(cascade, smoothstep(0.05, 0.3, profile.z));
            if (aeration > 0.0) {
                let curtain = curtain_foam(chute, water.time, aeration);
                ctx.foam = clamp(max(ctx.foam, curtain), 0.0, 1.0);
                ctx.veil = clamp(max(ctx.veil, curtain * aeration), 0.0, 1.0);
            }
            if (profile.w > 0.0) {
                ctx.foam = clamp(ctx.foam + boil_froth(profile.w), 0.0, 1.0);
                ctx.veil = clamp(ctx.veil + profile.w, 0.0, 1.0);
            }
            @if(WATER_ROCKS) {
                let widen = waterfall_spray_widen(rock, ctx.p.y, breaking_proxy(length(ctx.slope), profile.z, ocean_body));
                if (widen > 0.0) {
                    let splash = curtain_foam(chute, water.time, widen);
                    ctx.foam = clamp(max(ctx.foam, splash), 0.0, 1.0);
                    ctx.veil = clamp(max(ctx.veil, splash), 0.0, 1.0);
                }
            }
        }
        if (ctx.foam > 0.0) {
            pbr_input.N = tilt_normal(pbr_input.N, foam_normal_bump(ctx.p.xz, foam_flow, water.time) * ctx.foam);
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
            let ssr = ssr_reflection(in.position, ctx.p, pbr_input.N, pbr_input.V, pbr_input.material.perceptual_roughness, water.ssr_steps);
            mirror = mix(mirror, ssr.rgb, ssr.a);
        }
        let through = mix(window, mirror, tir) + water.optics.sky_horizon * cone_rim * WATER_CONE_RIM_GAIN;
        out.color = vec4<f32>(through, edge_fade);
    }

    @if(WATER_OPTICS) {
        if (front) {
            let in_scatter = water_volume_in_scatter(pbr_input.V, pbr_input.N, optical_depth, water.optics);
            under_term = under_term + in_scatter * edge_fade;
        }
    }

    @if(WATER_OPTICS) {
        if (front) {
            let crest_height = max(ctx.p.y - water.water_height, 0.0);
            let crest_thickness = smoothstep(0.0, 0.65, crest_height) * (0.4 + 0.6 * clamp(swell_tilt * 2.5, 0.0, 1.0));
            let sss_dir = normalize(water.optics.sun_direction + pbr_input.N * 0.45);
            let forward_sss = pow(max(dot(-pbr_input.V, sss_dir), 0.0), 4.0);
            under_term = under_term + (forward_sss * water.optics.sun_illuminance + water.optics.ambient_illuminance * 0.35) * crest_thickness * dye.shallow * WATER_SSS_GAIN;
        }
    }

    @if(WATER_FOAM) {
        if (front && ctx.veil > 0.0) {
            under_term = mix(under_term, foam_veil_tint(ctx.veil), foam_veil_mix(ctx.veil));
        }
    }

    if (front) {
        let sky = sky_reflection(reflection_eye(view.world_position, ctx.p, pbr_input.V, water.reflection_sphere, water.reflection_sphere_on), pbr_input.N, water.optics);
        var mirror = sky * WATER_SKY_GAIN;
        let mirror_weight = sky_reflectance(pbr_input.N, pbr_input.V) * edge_fade * (1.0 - ctx.foam);
        @if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE) {
            if (mirror_weight > WATER_MIRROR_SSR_FLOOR) {
                let ssr = ssr_reflection(in.position, ctx.p, pbr_input.N, pbr_input.V, pbr_input.material.perceptual_roughness, water.ssr_steps);
                mirror = mix(mirror, ssr.rgb, ssr.a);
            }
        }
        var glint = vec3<f32>(0.0);
        if (sun_glint_align(pbr_input.V, pbr_input.N, water.optics) > WATER_GLINT_GATE) {
            glint = sun_glint(pbr_input.V, tilt_normal(pbr_input.N, detail_glint_slope(ctx.p.xz, water.time, glint_footprint)), water.optics) * edge_fade;
        }
        out.color = vec4<f32>(out.color.rgb + mirror_weight * mirror + glint + (1.0 - mirror_weight) * under_term, out.color.a);
    }

    @if(WATER_FOAM) {
        var foam_tint = foam_sun_shade(pbr_input.N, water.optics);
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
