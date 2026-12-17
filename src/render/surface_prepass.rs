use std::collections::{HashMap, HashSet};

use bevy::{
    asset::RenderAssetUsages,
    camera::{ClearColorConfig, RenderTarget, visibility::RenderLayers},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    light::NotShadowCaster,
    prelude::*,
    render::{
        Render, RenderApp, RenderStartup, RenderSystems,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_asset::RenderAssets,
        render_resource::{
            BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries, Extent3d,
            PipelineCache, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages,
            TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
            binding_types::{sampler, texture_2d},
        },
        renderer::RenderDevice,
        texture::GpuImage,
    },
    window::PrimaryWindow,
};

use bevy_shader_kit::{PostProcessExtraBindGroup, install_shader_override};

use crate::render::{SURFACE_PREPASS_SHADER, UnderwaterPostProcess, WaterMaterial, WaterSurface};

const SURFACE_PREPASS_SOURCE: &str = include_str!("../shaders/water/surface_prepass.wesl");

pub const WATER_PREPASS_LAYER: usize = 2;

pub fn water_prepass_extra_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "water surface prepass layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                texture_2d(TextureSampleType::Float { filterable: false }),
                sampler(SamplerBindingType::NonFiltering),
                texture_2d(TextureSampleType::Float { filterable: false }),
            ),
        ),
    )
}

#[derive(Component, Clone, Copy)]
pub struct WaterPrepassMirror {
    pub source: Entity,
}

#[derive(Component)]
struct WaterPrepassCamera;

#[derive(Component, ExtractComponent, Clone, Default)]
#[extract_app(RenderApp)]
pub struct WaterPrepassView {
    pub surface: Handle<Image>,
    pub terrain: Handle<Image>,
}

#[derive(Resource, Default)]
struct WaterPrepassState {
    image: Handle<Image>,
    shader: Option<Handle<Shader>>,
    cameras: HashMap<Entity, Entity>,
    materials: HashMap<AssetId<WaterMaterial>, Handle<WaterMaterial>>,
}

pub struct WaterSurfacePrepassPlugin;

impl Plugin for WaterSurfacePrepassPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WaterPrepassState>()
            .add_plugins(ExtractComponentPlugin::<WaterPrepassView>::default())
            .add_systems(Startup, init_prepass_target)
            .add_systems(
                PostUpdate,
                (
                    mirror_water_surfaces,
                    sync_prepass_mirrors,
                    sync_prepass_materials,
                    sync_prepass_cameras,
                    resize_prepass_target,
                    sync_prepass_view_handles,
                )
                    .chain(),
            );
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<WaterPrepassBindings>()
            .add_systems(RenderStartup, init_prepass_sampler)
            .add_systems(
                Render,
                prepare_prepass_bind_groups.in_set(RenderSystems::PrepareResources),
            );
    }
}

fn init_prepass_target(
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<WaterPrepassState>,
    windows: Query<&Window>,
) {
    let size = windows
        .iter()
        .next()
        .map(|window| window.resolution.physical_size())
        .unwrap_or(UVec2::new(1, 1));
    let mut image = Image::new_uninit(
        Extent3d {
            width: size.x.max(1),
            height: size.y.max(1),
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        TextureFormat::Rg32Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage =
        TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
    state.image = images.add(image);
}

fn mirror_water_surfaces(
    mut commands: Commands,
    mut shaders: ResMut<Assets<Shader>>,
    sources: Query<
        (Entity, &Mesh3d, &MeshMaterial3d<WaterMaterial>, &GlobalTransform),
        Without<WaterPrepassMirror>,
    >,
    mirrors: Query<(Entity, &WaterPrepassMirror)>,
    mut state: ResMut<WaterPrepassState>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    if state.shader.is_none() {
        state.shader = Some(install_shader_override(
            &mut shaders,
            SURFACE_PREPASS_SOURCE.to_string(),
            SURFACE_PREPASS_SHADER.to_string(),
        ));
    }
    let mirrored: HashSet<Entity> = mirrors.iter().map(|(_, mirror)| mirror.source).collect();
    for (entity, mesh, material, transform) in &sources {
        if mirrored.contains(&entity) {
            continue;
        }
        let Some(source) = materials.get(material).cloned() else {
            continue;
        };
        let handle = match state.materials.get(&material.id()) {
            Some(handle) => handle.clone(),
            None => {
                let mut clone = source.clone();
                clone.extension.override_shader = state.shader.clone();
                let handle = materials.add(clone);
                state.materials.insert(material.id(), handle.clone());
                handle
            }
        };
        commands.spawn((
            Name::new("Water Surface Prepass Mirror"),
            mesh.clone(),
            MeshMaterial3d(handle),
            RenderLayers::layer(WATER_PREPASS_LAYER),
            NotShadowCaster,
            Transform::from_matrix(transform.to_matrix()),
            WaterPrepassMirror { source: entity },
        ));
    }
    for (mirror, link) in &mirrors {
        if sources.get(link.source).is_err() {
            commands.entity(mirror).despawn();
        }
    }
}

fn sync_prepass_mirrors(
    sources: Query<(&GlobalTransform, &Mesh3d), Without<WaterPrepassMirror>>,
    mut mirrors: Query<(&mut Transform, &mut Mesh3d, &WaterPrepassMirror)>,
) {
    for (mut transform, mut mesh, link) in &mut mirrors {
        let Ok((source_transform, source_mesh)) = sources.get(link.source) else {
            continue;
        };
        *mesh = source_mesh.clone();
        let (_, rotation, translation) = source_transform.to_scale_rotation_translation();
        transform.translation = translation;
        transform.rotation = rotation;
    }
}

fn sync_prepass_materials(
    mut state: ResMut<WaterPrepassState>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    state.materials.retain(|id, _| materials.contains(*id));
    for (id, handle) in state.materials.iter() {
        let Some(source) = materials.get(*id) else {
            continue;
        };
        let base = source.base.clone();
        let mut extension = source.extension.clone();
        extension.override_shader = state.shader.clone();
        let Some(mut clone) = materials.get_mut(handle) else {
            continue;
        };
        clone.base = base;
        clone.extension = extension;
    }
}

fn sync_prepass_cameras(
    mut commands: Commands,
    mut state: ResMut<WaterPrepassState>,
    mains: Query<
        (Entity, &Camera, &GlobalTransform, &Projection, &UnderwaterPostProcess),
        (With<UnderwaterPostProcess>, Without<WaterPrepassCamera>),
    >,
    mut prepass: Query<
        (&mut Camera, &mut Transform, &mut Projection),
        With<WaterPrepassCamera>,
    >,
) {
    let stale: Vec<(Entity, Entity)> = state
        .cameras
        .iter()
        .filter(|(main, entity)| !mains.contains(**main) || prepass.get(**entity).is_err())
        .map(|(main, entity)| (*main, *entity))
        .collect();
    for (main, entity) in stale {
        commands.entity(entity).despawn();
        state.cameras.remove(&main);
    }
    for (main, camera, transform, projection, underwater) in &mains {
        let Some(&entity) = state.cameras.get(&main) else {
            let spawned = commands
                .spawn((
                    Name::new("Water Surface Prepass Camera"),
                    Camera3d::default(),
                    Camera {
                        order: camera.order - 1,
                        is_active: underwater.enabled != 0,
                        clear_color: ClearColorConfig::Custom(Color::srgba(0.0, 0.0, 0.0, 0.0)),
                        ..default()
                    },
                    RenderLayers::layer(WATER_PREPASS_LAYER),
                    RenderTarget::Image(state.image.clone().into()),
                    Tonemapping::None,
                    DebandDither::Disabled,
                    Msaa::Off,
                    (*projection).clone(),
                    Transform::from_matrix(transform.to_matrix()),
                    WaterPrepassCamera,
                ))
                .id();
            state.cameras.insert(main, spawned);
            continue;
        };
        let Ok((mut prepass_camera, mut prepass_transform, mut prepass_projection)) =
            prepass.get_mut(entity)
        else {
            continue;
        };
        let (_, rotation, translation) = transform.to_scale_rotation_translation();
        prepass_camera.is_active = underwater.enabled != 0;
        prepass_transform.translation = translation;
        prepass_transform.rotation = rotation;
        *prepass_projection = (*projection).clone();
    }
}

fn resize_prepass_target(
    mut images: ResMut<Assets<Image>>,
    state: Res<WaterPrepassState>,
    windows: Query<&Window, With<PrimaryWindow>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let want = UVec2::new(
        window.resolution.physical_width().max(1),
        window.resolution.physical_height().max(1),
    );
    let Some(mut image) = images.get_mut(&state.image) else {
        return;
    };
    if image.size() != want {
        image.resize(Extent3d {
            width: want.x,
            height: want.y,
            depth_or_array_layers: 1,
        });
    }
}

fn sync_prepass_view_handles(
    mut commands: Commands,
    state: Res<WaterPrepassState>,
    surface: Option<Res<WaterSurface>>,
    materials: Res<Assets<WaterMaterial>>,
    mut views: Query<(Entity, Option<&mut WaterPrepassView>), With<UnderwaterPostProcess>>,
) {
    let terrain = surface
        .as_ref()
        .and_then(|surface| materials.get(&surface.material))
        .map(|material| material.extension.terrain_height.clone())
        .unwrap_or_default();
    for (entity, view) in &mut views {
        match view {
            Some(mut view) => {
                if view.surface != state.image || view.terrain != terrain {
                    view.surface = state.image.clone();
                    view.terrain = terrain.clone();
                }
            }
            None => {
                commands.entity(entity).insert(WaterPrepassView {
                    surface: state.image.clone(),
                    terrain: terrain.clone(),
                });
            }
        }
    }
}

#[derive(Resource, Default)]
struct WaterPrepassBindings {
    bound: HashMap<Entity, (AssetId<Image>, UVec2, AssetId<Image>, UVec2)>,
}

#[derive(Resource)]
struct WaterPrepassSampler(Sampler);

fn init_prepass_sampler(mut commands: Commands, device: Res<RenderDevice>) {
    commands.insert_resource(WaterPrepassSampler(device.create_sampler(&SamplerDescriptor {
        label: Some("water surface prepass sampler"),
        ..default()
    })));
}

fn prepare_prepass_bind_groups(
    mut commands: Commands,
    mut cache: ResMut<WaterPrepassBindings>,
    views: Query<(Entity, &WaterPrepassView)>,
    images: Res<RenderAssets<GpuImage>>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    sampler: Res<WaterPrepassSampler>,
) {
    let descriptor = water_prepass_extra_layout();
    let live: Vec<Entity> = views.iter().map(|(entity, _)| entity).collect();
    cache.bound.retain(|entity, _| live.contains(entity));
    for (entity, view) in &views {
        let (Some(surface), Some(terrain)) =
            (images.get(&view.surface), images.get(&view.terrain))
        else {
            continue;
        };
        let key = (
            view.surface.id(),
            UVec2::new(surface.texture.width(), surface.texture.height()),
            view.terrain.id(),
            UVec2::new(terrain.texture.width(), terrain.texture.height()),
        );
        if cache.bound.get(&entity) == Some(&key) {
            continue;
        }
        let layout = pipeline_cache.get_bind_group_layout(&descriptor);
        let bind_group = device.create_bind_group(
            Some("water surface prepass bind group"),
            &layout,
            &BindGroupEntries::sequential((
                &surface.texture_view,
                &sampler.0,
                &terrain.texture_view,
            )),
        );
        cache.bound.insert(entity, key);
        commands
            .entity(entity)
            .insert(PostProcessExtraBindGroup::<UnderwaterPostProcess>::new(bind_group));
    }
}
