use std::path::PathBuf;

use bevy::prelude::Handle;
use bevy_shader_kit::{
    DiscoveredShader, ShaderAssetRoot, ShaderKitConfig, ShaderKind, compose_wesl, scan_shader_files,
    test_utils::{MultiRootResolver, transpile_with},
};
use world_water::water_blueprint;

fn manifest(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn resolver() -> MultiRootResolver {
    MultiRootResolver::new()
        .with_package("world_water", manifest("src"))
        .with_package("bevy_shader_kit", manifest("../../crates/bevy_shader_kit/src"))
        .with_bevy_stubs()
}

fn game_assets() -> PathBuf {
    manifest("../../assets")
}

fn scanned(name: &str) -> DiscoveredShader {
    let config = ShaderKitConfig {
        roots: vec![ShaderAssetRoot::new(game_assets().to_string_lossy().to_string(), "")],
    };
    let file = scan_shader_files(&config)
        .into_iter()
        .find(|file| file.name == name)
        .unwrap_or_else(|| panic!("{name} must be found under the game's assets root"));
    DiscoveredShader {
        name: file.name,
        asset_path: file.asset_path,
        path: file.path,
        prefix: file.prefix,
        package: file.package,
        handle: Handle::default(),
        kind: file.kind,
        hooks: file.hooks,
        source: file.source,
    }
}

#[test]
fn the_shipped_hook_is_found_as_a_library_targeting_the_water_stage() {
    let shader = scanned("water/tide_tint");
    assert_eq!(shader.kind, ShaderKind::Library);
    assert_eq!(shader.hooks, vec!["hook_post_lighting".to_string()]);
    assert_eq!(shader.module_path(), "bevy_shader_kit::shaders::water::tide_tint");
}

#[test]
fn the_shipped_hook_composes_into_the_water_shader() {
    let modification = scanned("water/tide_tint")
        .library_modification()
        .expect("a runtime hook file is a modification");
    let composed = compose_wesl(&water_blueprint(), &[modification]);
    assert!(
        composed.source.contains("let glow = 0.05"),
        "the hook body must land in the composed shader"
    );
    assert!(
        composed.source.contains("world_water::shaders::water::types::"),
        "the composed shader must import water types from the crate that ships them"
    );
    assert!(
        !composed.source.contains("bevy_shader_kit::shaders::water::"),
        "the kit no longer ships water, so nothing may import water from it"
    );
}

#[test]
fn the_shipped_hook_transpiles_with_the_water_blueprint() {
    let modification = scanned("water/tide_tint")
        .library_modification()
        .expect("a runtime hook file is a modification");
    let composed = compose_wesl(&water_blueprint(), &[modification]);
    let resolver =
        resolver().with_overlay("world_water::shaders::composed", composed.source.clone());
    if let Err(error) = transpile_with(&resolver, "world_water", "shaders/composed", false) {
        panic!("the hot-reloaded water shader failed to transpile:\n{error}");
    }
}
