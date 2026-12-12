use bevy_shader_kit::{ShaderBlueprint, ShaderHook, ShaderSlot, source_blueprint_in};

const WATER_SHADER_SOURCE: &str = include_str!("shaders/water/water.wesl");

const WATER_SLOTS: [ShaderSlot; 13] = [
    ShaderSlot {
        hook: ShaderHook::SurfaceDetail,
        default: "    @if(WATER_DETAIL) {\n        ctx.detail = detail_slope(ctx.p.xz, water.time);\n        ctx.slope = ctx.detail * detail.normal_gain;\n    }\n    @if(WATER_FFT) {\n        let fft_s = fft_surface(ctx.p.xz, water.time);\n        ctx.detail = ctx.detail * fft_s.w;\n        ctx.slope = ctx.slope + fft_s.xy;\n        ctx.fft_foam = fft_s.z;\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::RippleField,
        default: "    @if(WATER_RIPPLES) {\n        ctx.ripple = ripple_slope(ctx.p.xz, water.time);\n        ctx.slope = ctx.slope + ctx.ripple * water.ripple_normal;\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::DepthSample,
        default: "        let surface_view_z = depth_ndc_to_view_z(in.position.z);\n        @if(WATER_REFRACT) {\n            var refraction_strength: f32 = water.refraction * edge_fade;\n            @if(WATER_COAST) {\n                refraction_strength = refraction_strength * smoothstep(0.0, coast_feather, geo_depth);\n            }\n            let probe = refracted_probe(in.position, refracted_uv(ctx.slope, refraction_strength, surface_view_z));\n            var behind_view_z = depth_ndc_to_view_z(prepass_depth(probe, 0u));\n            if (surface_view_z < behind_view_z) {\n                behind_view_z = depth_ndc_to_view_z(prepass_depth(in.position, 0u));\n            }\n            ctx.depth = clamp(surface_view_z - behind_view_z, 0.0, water.optics.max_depth);\n        }\n        @if(!WATER_REFRACT) {\n            let behind_view_z = depth_ndc_to_view_z(prepass_depth(in.position, 0u));\n            ctx.depth = clamp(surface_view_z - behind_view_z, 0.0, water.optics.max_depth);\n        }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::BodyDye,
        default: "    @if(WATER_DYE || WATER_CAUSTICS) {\n        ctx.blend = depth_blend(ctx.depth);\n    }\n    @if(WATER_DYE) {\n        if (front) {\n            ctx.tint = depth_tint(ctx.blend);\n            let dyed = transmitted_tint(ctx.blend, ctx.tint);\n            pbr_input.material.base_color = vec4<f32>(mix(vec3<f32>(1.0), dyed, edge_fade), pbr_input.material.base_color.a);\n        }\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamEdge,
        default: "        var shore_edge = shore_edge_mask(ctx.depth, water.foam_width);\n        @if(WATER_COAST) {\n            shore_edge = shore_edge * shore_foam_lip(min(ctx.depth, geo_depth));\n        }\n        ctx.edge = max(shore_edge, ripple_foam_edge(length(ctx.ripple), water.ripple_foam));\n        @if(WATER_FFT) {\n            ctx.edge = max(ctx.edge, ctx.fft_foam);\n        }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamPattern,
        default: "        ctx.pattern = foam_web(ctx.p.xz, water.time);\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamRoughness,
        default: "            pbr_input.material.perceptual_roughness = apply_foam_roughness(pbr_input.material.perceptual_roughness, ctx.foam);\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::Caustics,
        default: "    @if(WATER_CAUSTICS) {\n        if (front) {\n            let caustic = caustic_gain(caustic_pattern(ctx.p.xz, water.time), ctx.blend);\n            pbr_input.material.base_color = vec4<f32>(pbr_input.material.base_color.rgb * (1.0 + caustic), pbr_input.material.base_color.a);\n        }\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::PreLighting,
        default: "",
        locator: Some("    out.color = apply_pbr_lighting(pbr_input);\n"),
    },
    ShaderSlot {
        hook: ShaderHook::PostLighting,
        default: "    if (front) {\n        let sky = sky_reflection(reflection_eye(view.world_position, ctx.p, pbr_input.V, water.reflection_sphere, water.reflection_sphere_on), pbr_input.N, water.optics);\n        out.color = vec4<f32>(out.color.rgb + view.exposure * sky * edge_fade * (1.0 - ctx.foam), out.color.a);\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::VolumeOptics,
        default: "        if (front) {\n            let in_scatter = water_volume_in_scatter(pbr_input.V, pbr_input.N, ctx.depth, water.optics.scattering, water.optics.absorption, water.optics.sun_direction, water.optics.sun_illuminance, water.optics.ambient_illuminance, water.optics.phase_g);\n            out.color = vec4<f32>(out.color.rgb + in_scatter * edge_fade, out.color.a);\n        }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamShade,
        default: "            out.color = vec4<f32>(blend_foam_color(out.color.rgb, foam_tint, ctx.foam), max(out.color.a, ctx.foam));\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::PostProcess,
        default: "",
        locator: Some("    return out;\n}\n"),
    },
];

pub fn water_blueprint() -> ShaderBlueprint {
    source_blueprint_in("water", WATER_SHADER_SOURCE, &WATER_SLOTS, "world_water")
}
