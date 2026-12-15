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
        "water/lbm_swe",
        "water/swe_boundaries",
        "water/swe_height",
        "water/swe_velocity",
        "water/swe_particles",
        "water/foam_sim",
        "water/foam_trail",
        "water/surface_wave",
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
        "water/foam_grid",
        "water/swe_grid",
        "water/caustics",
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
        ("DEPTH_PREPASS", true),
        ("VIEW_TRANSMISSION_TEXTURE", true),
        ("VERTEX_POSITIONS", true),
        ("VERTEX_NORMALS", true),
    ]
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
            wgsl.contains("foam_web"),
            "WATER_FOAM must keep the foam pattern"
        );
        assert!(
            wgsl.contains("wake_far_field"),
            "the analytic wake must cross-fade with the near-field wave grid"
        );
        assert!(
            wgsl.contains("detail_footprint") && wgsl.contains("clip_from_world"),
            "the detail octaves must be gated by an analytic footprint, since screen derivatives \
             jump across clipmap ring boundaries"
        );
        assert_eq!(
            wgsl.contains("fft_surface"),
            fft,
            "the FFT surface branch must follow WATER_FFT"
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
fn the_wet_sand_shader_validates_as_wgsl() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/terrain/wet_sand.wesl");
    resolver
        .validate("world_water", "shaders/terrain/wet_sand", source)
        .unwrap_or_else(|error| panic!("wet_sand.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(
        &resolver,
        "world_water",
        "shaders/terrain/wet_sand",
        &[],
        true,
    )
    .expect("the wet sand shader transpiles");
    assert!(
        wgsl.contains("terrain_height_at"),
        "the wet band must follow the same ground the water shades against"
    );
    assert!(
        wgsl.contains("flood_depth_at"),
        "standing flood must soak the sand"
    );
    assert!(
        wgsl.contains("swe_foam_at"),
        "plunge-pool foam must froth the wet sand"
    );
}

#[test]
fn the_spray_billboard_validates_as_wgsl() {
    let (resolver, _) = shader_tree();
    let source = include_str!("../src/shaders/water/swe_spray.wesl");
    resolver
        .validate("world_water", "shaders/water/swe_spray", source)
        .unwrap_or_else(|error| panic!("swe_spray.wesl failed WGSL validation:\n{error}"));
    let wgsl = transpile_with_defs(
        &resolver,
        "world_water",
        "shaders/water/swe_spray",
        &[],
        true,
    )
    .expect("the spray billboard shader transpiles");
    assert!(
        wgsl.contains("position_world_to_clip"),
        "the puffs must be projected through the view"
    );
    assert!(
        wgsl.contains("world_from_view"),
        "the puff basis must come from the camera"
    );
    assert!(
        wgsl.contains("swe_pos"),
        "the billboards must be the SWE particles"
    );
    assert!(wgsl.contains("discard"), "the puffs must be round");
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
