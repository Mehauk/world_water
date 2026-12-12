use std::collections::BTreeMap;
use std::path::PathBuf;

use bevy_shader_kit::discovery::collect_shaders;
use bevy_shader_kit::test_utils::{MultiRootResolver, validate_shader_tree};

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
        "water/optics",
    ] {
        assert!(
            report.libraries.iter().any(|name| name == expected),
            "{expected} was skipped; checked {:?}",
            report.libraries
        );
    }
    report.unwrap();
}
