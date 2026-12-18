use bevy_shader_kit::{
    ShaderHook, ShaderHookPoint, ShaderModification, compose_wesl,
};
use world_water::water_blueprint;

fn glue(source: &str) -> String {
    source
        .replace("bevy_shader_kit::shaders::", "package::shaders::")
        .replace("world_water::shaders::", "package::shaders::")
        .split_whitespace()
        .collect::<String>()
        .replace(",}", "}")
}

#[test]
fn water_blueprint_composes_with_default_slots() {
    let composed = compose_wesl(&water_blueprint(), &[]);
    assert!(composed.source.contains("prepass_depth(in.position, 0u)"));
    assert!(composed
        .source
        .contains("ctx.pattern = foam_lace(ctx.p.xz, foam_flow, water.time, pixel_footprint);"));
    assert!(composed.source.contains("water_volume_in_scatter(pbr_input.V"));
    assert!(composed.source.ends_with("    return out;\n}\n"));
}

#[test]
fn water_blueprint_reproduces_the_shipped_shader() {
    let shipped = include_str!("../src/shaders/water/water.wesl");
    let composed = compose_wesl(&water_blueprint(), &[]).source;
    assert_eq!(
        glue(&composed),
        glue(shipped),
        "composed shaders name the kit package explicitly, otherwise they match the shipped shader"
    );
}

#[test]
fn wake_trail_swaps_pattern_without_touching_roughness() {
    let mut wake = ShaderModification::new("wake");
    wake.imports = vec!["import world_water::extra::wake::wake_pattern;".to_string()];
    wake.hooks = vec![
        ShaderHookPoint::replace(
            ShaderHook::FoamPattern,
            "        ctx.pattern = wake_pattern(ctx.p.xz, water.time);\n",
        ),
        ShaderHookPoint::append(
            ShaderHook::FoamEdge,
            "        ctx.obstacle_edge = max(ctx.obstacle_edge, wake_edge(ctx.p));\n",
        ),
    ];
    let composed = compose_wesl(&water_blueprint(), &[wake]);
    assert!(composed.source.contains("wake_pattern(ctx.p.xz, water.time)"));
    assert!(!composed.source.contains("ctx.pattern = scrolling_fbm_2d"));
    assert!(composed.source.contains("wake_edge(ctx.p)"));
    assert!(
        composed
            .source
            .contains("apply_foam_roughness(pbr_input.material.perceptual_roughness, ctx.foam);")
    );
}

#[test]
fn the_water_blueprint_is_registered_by_the_water_plugin() {
    let blueprint = water_blueprint();
    assert_eq!(blueprint.name, "water");
    for stage in [
        "surface_detail",
        "ripple_field",
        "depth_sample",
        "body_dye",
        "foam_edge",
        "foam_pattern",
        "foam_roughness",
        "caustics",
        "pre_lighting",
        "post_lighting",
        "volume_optics",
        "foam_shade",
        "post_process",
    ] {
        assert!(blueprint.has_slot(stage), "the water blueprint lost its {stage} slot");
    }
}

