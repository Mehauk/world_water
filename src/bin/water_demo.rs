use std::path::PathBuf;

use bevy::{
    camera::primitives::Aabb,
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    core_pipeline::tonemapping::Tonemapping,
    gltf::{
        GltfExtras, GltfMaterialExtras, GltfMaterialName, GltfMeshExtras, GltfMeshName,
        GltfSceneExtras, GltfSceneName,
    },
    light::GlobalAmbientLight,
    pbr::MaterialPlugin,
    prelude::*,
};
use bevy_shader_kit::{
    ShaderKitPlugin, SkyAtmosphere, SkyExt, SkyMaterial, TerrainKitPlugin, WaterKitPlugin,
    WetSandMaterial,
};
use world_water::WaterPlugin;
use world_water::boat::BoatPlugin;
use world_water::demo::{DemoCamera, DemoPlugin};

fn main() {
    let mut asset_plugin = AssetPlugin::default();
    asset_plugin.file_path = asset_root();
    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(asset_plugin))
        .add_plugins(ShaderKitPlugin)
        .add_plugins(WaterKitPlugin)
        .add_plugins(TerrainKitPlugin)
        .add_plugins(WaterPlugin)
        .add_plugins(BoatPlugin)
        .add_plugins(DemoPlugin)
        .add_plugins(FreeCameraPlugin)
        .add_plugins(MaterialPlugin::<SkyMaterial>::default())
        .add_plugins(MaterialPlugin::<WetSandMaterial>::default())
        .insert_resource(GlobalAmbientLight {
            color: Color::srgb(0.6, 0.72, 0.85),
            brightness: 260.0,
            ..default()
        })
        .add_plugins(bevy_brp_extras::BrpExtrasPlugin::default());
    register_scene_types(&mut app);
    app.add_systems(Startup, spawn_view);
    app.run();
}

fn register_scene_types(app: &mut App) {
    app.register_type::<Transform>()
        .register_type::<TransformTreeChanged>()
        .register_type::<GlobalTransform>()
        .register_type::<Name>()
        .register_type::<Children>()
        .register_type::<ChildOf>()
        .register_type::<Visibility>()
        .register_type::<InheritedVisibility>()
        .register_type::<ViewVisibility>()
        .register_type::<Aabb>()
        .register_type::<Mesh3d>()
        .register_type::<MeshMaterial3d<StandardMaterial>>()
        .register_type::<GltfExtras>()
        .register_type::<GltfSceneExtras>()
        .register_type::<GltfSceneName>()
        .register_type::<GltfMeshExtras>()
        .register_type::<GltfMeshName>()
        .register_type::<GltfMaterialExtras>()
        .register_type::<GltfMaterialName>();
}

fn asset_root() -> String {
    let beside_manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets");
    let base = bevy_shader_kit::root_base("assets").unwrap_or(beside_manifest);
    let absolute = std::path::absolute(&base).unwrap_or(base);
    absolute.display().to_string().replace('\\', "/")
}

fn spawn_view(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut sky_materials: ResMut<Assets<SkyMaterial>>,
) {
    commands.spawn((
        Name::new("Demo Camera"),
        Camera3d::default(),
        Tonemapping::AcesFitted,
        Projection::Perspective(PerspectiveProjection {
            far: 24000.0,
            ..default()
        }),
        DemoCamera,
        FreeCamera {
            walk_speed: 25.0,
            run_speed: 120.0,
            ..default()
        },
        Transform::from_xyz(-390.0, 215.0, 390.0).looking_at(Vec3::new(20.0, 0.0, -20.0), Vec3::Y),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(0.98, 0.95, 0.82),
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(0.0, 0.0, 0.0).looking_at(Vec3::new(0.35, -0.6, -0.25), Vec3::Y),
    ));

    commands.spawn((
        Name::new("SkyBox"),
        Mesh3d(meshes.add(Cuboid::new(2.0, 1.0, 1.0))),
        MeshMaterial3d(sky_materials.add(SkyMaterial {
            base: StandardMaterial {
                cull_mode: None,
                ..default()
            },
            extension: SkyExt {
                atmosphere: SkyAtmosphere {
                    sun_direction: Vec3::new(-0.35, 0.6, 0.25).normalize(),
                    ..default()
                },
            },
        })),
        Transform::from_scale(Vec3::splat(12000.0)),
    ));
}
