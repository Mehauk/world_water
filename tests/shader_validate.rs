use std::collections::BTreeMap;
use std::path::PathBuf;

use bevy_shader_kit::compose_wesl;
use bevy_shader_kit::discovery::collect_shaders;
use bevy_shader_kit::test_utils::{MultiRootResolver, transpile_with_defs, validate_shader_tree};
use world_water::water_blueprint;

fn manifest(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn shader_tree() -> (MultiRootResolver, BTreeMap<String, String>) {
    let resolver = MultiRootResolver::new()
        .with_package("world_water", manifest("src"))
        .with_package("bevy_shader_kit", manifest("../../crates/bevy_shader_kit/src"))
        .with_bevy_stubs();
    let files = collect_shaders(&manifest("src/shaders"));
    (resolver, files)
}

#[test]
fn every_self_contained_entry_point_validates_as_wgsl() {
    let (resolver, files) = shader_tree();
    let report = validate_shader_tree(&resolver, "world_water", "shaders", &files);
    for expected in [
        "water/cdlod_quadtree",
        "water/subd_ocean",
        "water/subd_sort",
        "water/screen_space_grid",
        "water/surface_wave",
        "water/foam_sim",
        "water/water_prepass",
        "water/hex_tiling",
        "water/lean",
        "water/fft_synth",
    ] {
        assert!(
            report.entry_points.iter().any(|name| name == expected),
            "{expected} was skipped; checked {:?}",
            report.entry_points
        );
    }
    report.unwrap();
}

#[test]
fn every_self_contained_library_validates_as_wgsl() {
    let (resolver, files) = shader_tree();
    let report = validate_shader_tree(&resolver, "world_water", "shaders", &files);
    assert!(
        report.libraries.len() > 15,
        "only {} libraries were checked",
        report.libraries.len()
    );
    for expected in [
        "water/types",
        "water/fft",
        "water/coast",
        "water/foam",
        "water/foam_advect",
        "water/waterfall",
        "water/caustics",
        "water/wetness",
    ] {
        assert!(
            report.libraries.iter().any(|name| name == expected),
            "{expected} was skipped; checked {:?}",
            report.libraries
        );
    }
    report.unwrap();
}

fn water_defs(fft: bool, body_foam: bool) -> Vec<(&'static str, bool)> {
    vec![
        ("WATER_FOAM", true),
        ("WATER_OPTICS", true),
        ("WATER_RIPPLES", true),
        ("WATER_BODY_FOAM", body_foam),
        ("WATER_DETAIL", true),
        ("WATER_DYE", true),
        ("WATER_CAUSTICS", true),
        ("WATER_REFRACT", true),
        ("WATER_FFT", fft),
        ("WATER_COAST", true),
        ("WATER_FOAM_ADVECT", fft),
        ("DEPTH_PREPASS", true),
        ("VIEW_TRANSMISSION_TEXTURE", true),
        ("VERTEX_POSITIONS", true),
        ("VERTEX_NORMALS", true),
        ("VERTEX_UVS_A", true),
        ("VERTEX_UVS_B", true),
        ("VERTEX_COLORS", true),
    ]
}

#[test]
fn the_advected_foam_read_wraps_the_grid_offset() {
    let (resolver, _) = shader_tree();
    let composed = compose_wesl(&water_blueprint(), &[]);
    let resolver =
        resolver.with_overlay("world_water::shaders::composed", composed.source.clone());
    let defs = water_defs(true, true);
    let wgsl = transpile_with_defs(&resolver, "world_water", "shaders/composed", &defs, true)
        .expect("the composed water shader transpiles");
    assert!(
        wgsl.contains("foam_field.offset"),
        "the sim writes foam at cell + offset, so the material read must add the same offset"
    );
}

#[test]
fn the_advected_foam_gate_tests_the_window_not_the_torus() {
    let source = include_str!("../src/shaders/water/foam_advect.wesl");
    assert!(
        source.contains(
            "if (local.x < -0.5 || local.y < -0.5 || local.x > size.x - 0.5 || local.y > size.y - 0.5)"
        ),
        "the outside-grid gate must run on window-relative coords, before the torus offset is added"
    );
}

#[test]
fn the_clear_strips_erase_the_newly_exposed_edge() {
    let source = include_str!("../src/shaders/water/foam_sim.wesl");
    assert!(
        source.contains(
            "select(foam_sim.offset_x + foam_sim.advance_x, foam_sim.offset_x, foam_sim.advance_x > 0)"
        ),
        "a +advance move newly covers texels [offset, offset+advance); the clear must start there"
    );
    assert!(
        source.contains(
            "select(foam_sim.offset_y + foam_sim.advance_y, foam_sim.offset_y, foam_sim.advance_y > 0)"
        ),
        "a +advance move newly covers texels [offset, offset+advance); the clear must start there"
    );
    assert!(
        source.contains("if (cell.x < 0 || cell.y < 0 || cell.x >= size || cell.y >= size)"),
        "reads outside the window must return empty foam, not alias the far side of the torus"
    );
}

#[test]
fn the_composed_water_fragment_shader_validates_as_wgsl() {
    for (fft, body_foam) in [(false, false), (true, true)] {
        let (resolver, _) = shader_tree();
        let composed = compose_wesl(&water_blueprint(), &[]);
        let resolver =
            resolver.with_overlay("world_water::shaders::composed", composed.source.clone());
        let defs = water_defs(fft, body_foam);
        resolver
            .validate_with_defs("world_water", "shaders/composed", &composed.source, &defs)
            .unwrap_or_else(|error| {
                panic!("the composed water shader (fft {fft}) failed WGSL validation:\n{error}")
            });
        let wgsl = transpile_with_defs(&resolver, "world_water", "shaders/composed", &defs, true)
            .expect("the composed water shader transpiles");
        assert!(
            wgsl.contains("prepass_depth"),
            "DEPTH_PREPASS must keep the depth probe"
        );
        assert!(
            wgsl.contains("foam_lace"),
            "WATER_FOAM must keep the foam pattern"
        );
        assert_eq!(
            wgsl.contains("fft_surface"),
            fft,
            "the FFT surface branch must follow WATER_FFT"
        );
        assert_eq!(
            wgsl.contains("advected_foam_at"),
            fft,
            "the advected foam read must follow WATER_FOAM_ADVECT"
        );
        assert_eq!(
            wgsl.contains("volume_sample_world"),
            body_foam,
            "the body SDF branch must follow WATER_BODY_FOAM"
        );
    }
}

#[test]
fn the_water_vertex_shader_validates_as_wgsl() {
    let source = include_str!("../src/shaders/water/water_vertex.wesl");
    for fft in [false, true] {
        let (resolver, _) = shader_tree();
        let defs = water_defs(fft, false);
        resolver
            .validate_with_defs("world_water", "shaders/water/water_vertex", source, &defs)
            .unwrap_or_else(|error| {
                panic!("water_vertex.wesl (fft {fft}) failed WGSL validation:\n{error}")
            });
        let wgsl = transpile_with_defs(
            &resolver,
            "world_water",
            "shaders/water/water_vertex",
            &defs,
            true,
        )
        .expect("the water vertex shader transpiles");
        assert!(
            wgsl.contains("terrain_height_at"),
            "VERTEX_POSITIONS must keep the terrain clamp"
        );
        assert_eq!(
            wgsl.contains("fft_vertex_displacement"),
            fft,
            "the FFT displacement branch must follow WATER_FFT"
        );
        assert_eq!(
            wgsl.contains("swell_offset"),
            !fft,
            "the Gerstner branch must be taken only without WATER_FFT"
        );
    }
}

#[test]
fn each_ring_carries_its_own_step_into_the_vertex_stage() {
    let vertex = include_str!("../src/shaders/water/water_vertex.wesl");
    let surface = include_str!("../src/shaders/water/surface.wesl");
    assert!(
        vertex.contains("mesh_edge = vertex.uv_b.x;"),
        "the ring step must reach the vertex stage from the mesh"
    );
    assert!(
        vertex.contains("chute, profile, mesh_edge)"),
        "the ring step must reach the surface shape"
    );
    assert!(
        surface.contains("if (ocean_body && mesh_edge > 0.0) {"),
        "the mesh step must replace the shared uniform on the ocean only"
    );
    assert_eq!(
        surface.matches("water.swell_edge_length").count(),
        1,
        "the shared uniform survives only as the fallback for body meshes"
    );
}

#[test]
fn the_wetness_library_validates_as_wgsl() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/water/wetness.wesl");
    resolver
        .validate("world_water", "shaders/water/wetness", source)
        .unwrap_or_else(|error| panic!("wetness.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(
        &resolver,
        "world_water",
        "shaders/water/wetness",
        &[],
        false,
    )
    .expect("the wetness library transpiles");
    assert!(
        wgsl.contains("flood_fade"),
        "standing flood must soak the shore"
    );
    assert!(
        wgsl.contains("max(water_height, wetness_height)"),
        "the wet band rides the higher of the sea level and the soaked line"
    );
    assert!(
        wgsl.contains("apply_wet_pbr"),
        "the wet PBR response ships with the library"
    );
}

#[test]
fn the_foam_library_ships_both_foam_layers() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/water/foam.wesl");
    resolver
        .validate("world_water", "shaders/water/foam", source)
        .unwrap_or_else(|error| panic!("foam.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(&resolver, "world_water", "shaders/water/foam", &[], false)
        .expect("the foam library transpiles");
    assert!(
        wgsl.contains("flow_advect_uv"),
        "the surface lace must be advected by the local flow"
    );
    assert!(
        wgsl.contains("fract("),
        "the lace scroll must wrap per cell so it never pops"
    );
    assert!(
        wgsl.contains("foam_subsurface"),
        "the aerated bubble veil ships with the library"
    );
    assert!(
        wgsl.contains("foam_sun_shade"),
        "the foam must be wrap-lit by the sun, not flat-tinted"
    );
    assert!(
        wgsl.contains("FOAM_BUBBLE_FADE_FAR"),
        "the fine lace must fade on a pixel footprint, not a view distance"
    );
}

#[test]
fn the_foam_sim_compute_keeps_its_own_bindings() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/water/foam_sim.wesl");
    resolver
        .validate("world_water", "shaders/water/foam_sim", source)
        .unwrap_or_else(|error| panic!("foam_sim.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(&resolver, "world_water", "shaders/water/foam_sim", &[], true)
        .expect("the foam sim transpiles");
    assert!(
        wgsl.contains("foam_advect_step") && wgsl.contains("foam_clear_strips"),
        "both foam passes must survive transpilation"
    );
    assert!(
        !wgsl.contains("binding(119)"),
        "the material wake uniform must not leak into the compute module"
    );
    assert!(
        wgsl.contains("rg16float"),
        "the foam field must stay a 16-bit ping-pong"
    );
}

#[test]
fn the_foam_sim_injects_events_not_recorded_history() {
    let source = include_str!("../src/shaders/water/foam_sim.wesl");
    assert!(
        !source.contains("WakeSet") && !source.contains("foam_wakes"),
        "the wake already carries its own trail; the field must not hold a second one"
    );
    assert!(
        source.contains("max(spread.x * exp(-foam_sim.decay * foam_sim.dt), source)"),
        "sources must floor the field, not accumulate into it frame over frame"
    );
    assert!(
        source.contains("rock_break_foam"),
        "rock foam must be driven by the surge that breaks it"
    );
    assert!(
        !source.contains("rock_foam_edge"),
        "the calm-water stain must not be a sim source"
    );
    assert!(
        !source.contains("swell_normal"),
        "a global swell tilt is not an event; it foams every enclosed pool on the map"
    );
    assert!(
        source.contains("swell_height"),
        "the field still needs the swelled waterline to know what a rock washes"
    );
    assert!(
        source.contains("rock_break_foam(obs, surge, water_y)"),
        "the surge that rings a rock is the flow reaching it, nothing else"
    );
    assert!(
        source.contains("smoothstep(FOAM_SIM_CHUTE_FLOOR, FOAM_SIM_CHUTE_CEIL, flow.a) * falling"),
        "a baked grade foams only where water is actually moving over it"
    );
    assert!(
        source.contains("let falling = smoothstep(FOAM_SIM_CHUTE_FLOW_FLOOR, FOAM_SIM_CHUTE_FLOW_CEIL, speed);"),
        "the gate on a chute is the speed of the water, not the steepness of the ground"
    );
    let obstacles = include_str!("../src/shaders/water/obstacle_math.wesl");
    let break_at = obstacles
        .find("fn rock_break_foam")
        .expect("the surge-driven rock source ships");
    let edge_at = obstacles
        .find("fn rock_foam_edge")
        .expect("the stain keeps its calm floor");
    assert!(
        !obstacles[break_at..edge_at].contains("OBSTACLE_FOAM_CALM"),
        "a rock at rest in calm water must inject no foam"
    );
}

#[test]
fn the_water_shader_fades_foam_on_pixels_not_view_distance() {
    let shipped = include_str!("../src/shaders/water/water.wesl");
    assert!(
        !shipped.contains("view_fade"),
        "the hard 60 m foam cutoff must be gone"
    );
    assert!(
        shipped.contains("fwidth(ctx.p.xz)"),
        "foam detail must be gated on the screen-space footprint"
    );
    for channel in [
        "ctx.shore_edge",
        "ctx.crest_edge",
        "ctx.river_edge",
        "ctx.obstacle_edge",
        "ctx.advected_foam",
    ] {
        assert!(
            shipped.contains(channel),
            "{channel} must stay a separate foam channel"
        );
    }
}

#[test]
fn the_underwater_post_process_shader_validates_as_wgsl() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/post_process/underwater.wesl");
    resolver
        .validate("world_water", "shaders/post_process/underwater", source)
        .unwrap_or_else(|error| panic!("underwater.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(
        &resolver,
        "world_water",
        "shaders/post_process/underwater",
        &[],
        true,
    )
    .expect("the underwater shader transpiles");
    assert!(
        wgsl.contains("beer_lambert_in_scatter"),
        "the in-scatter integral must survive transpilation"
    );
    assert!(
        wgsl.contains("swell_height"),
        "the lens waterline must track the swell set"
    );
}
