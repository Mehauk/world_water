use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::RenderAssets,
        render_resource::{
            BindGroupEntry, BindGroupLayoutDescriptor, BindingResource, Buffer, BufferDescriptor,
            BufferUsages, CachedComputePipelineId, Extent3d, PipelineCache, ShaderType,
            TextureDimension, TextureFormat, TextureUsages,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
    },
};
use bevy_shader_kit::compute::{
    bind_group, dispatch, encode_uniform, groups_for, queue_compute, sampled_2d,
    sampled_2d_unfilterable, storage_2d_write, uniform,
};

use crate::bodies::bake::BakedWaterField;
use crate::ocean::quality::WaterQualityConfig;
use crate::ocean::{SeaState, SeaViewer};
use crate::render::{SwellSet, WakeSet, WaterMaterial, WaterSurface, WorldField};
use crate::simulation::wake::WakeField;

pub const FOAM_SIM_SIZE: u32 = 512;
pub const FOAM_SIM_TEXEL: f32 = 0.5;
pub const FOAM_SIM_SHADER_PATH: &str = "embedded://world_water/shaders/water/foam_sim.wesl";

const FOAM_FORMAT: TextureFormat = TextureFormat::Rg16Float;
const FLOW_FORMAT: TextureFormat = TextureFormat::Rgba32Float;
const FOAM_WORKGROUP: u32 = 8;
const FOAM_DECAY: f32 = 0.35;
const FOAM_AERATION_DECAY: f32 = 0.12;
const FOAM_DIFFUSE: f32 = 0.08;
const FOAM_CREST_GAIN: f32 = 0.5;
const FOAM_WAKE_GAIN: f32 = 1.0;
const FOAM_RIVER_GAIN: f32 = 0.6;
const FOAM_MAX_DT: f32 = 0.1;

#[repr(C)]
#[derive(Clone, Copy, ShaderType)]
struct FoamSimUniform {
    bounds_min: Vec2,
    size: u32,
    waterline: f32,
    offset: IVec2,
    advance: IVec2,
    texel: f32,
    dt: f32,
    decay: f32,
    aeration_decay: f32,
    diffuse: f32,
    crest_gain: f32,
    wake_gain: f32,
    river_gain: f32,
    time: f32,
    edge_len: f32,
    rocks: f32,
}

#[derive(Resource, ExtractResource, Clone, Default)]
#[extract_app(RenderApp)]
pub struct FoamSimInputs {
    pub enabled: bool,
    pub shader: Handle<Shader>,
    pub read: Handle<Image>,
    pub write: Handle<Image>,
    pub flow: Handle<Image>,
    pub flow_field: WorldField,
    pub obstacle: Handle<Image>,
    pub obstacle_field: WorldField,
    pub rocks: bool,
    pub swells: SwellSet,
    pub wakes: WakeSet,
    pub bounds_min: Vec2,
    pub offset: IVec2,
    pub advance: IVec2,
    pub time: f32,
    pub dt: f32,
    pub waterline: f32,
}

#[derive(Resource)]
struct FoamFieldAssets {
    shader: Handle<Shader>,
    placeholder: Handle<Image>,
}

#[derive(Resource)]
struct FoamGridState {
    read: Handle<Image>,
    write: Handle<Image>,
    flow: Handle<Image>,
    flow_field: WorldField,
    offset: IVec2,
    bounds_min: Vec2,
    seeded: bool,
}

pub struct FoamAdvectPlugin;

impl Plugin for FoamAdvectPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FoamSimInputs>()
            .add_plugins(ExtractResourcePlugin::<FoamSimInputs>::default())
            .add_systems(Startup, init_foam_field_assets)
            .add_systems(
                Update,
                (upload_foam_flow_field, sync_foam_inputs, sync_foam_materials).chain(),
            );
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.init_resource::<FoamSimGpu>();
        render_app.add_systems(
            Render,
            advance_foam_field.in_set(RenderSystems::PrepareResources),
        );
    }
}

fn foam_image(extent: u32, format: TextureFormat, storage: bool) -> Image {
    let fill = vec![0u8; format.block_copy_size(None).unwrap() as usize];
    let mut image = Image::new_fill(
        Extent3d {
            width: extent,
            height: extent,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &fill,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING;
    if storage {
        image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
    }
    image
}

fn init_foam_field_assets(
    mut images: ResMut<Assets<Image>>,
    asset_server: Res<AssetServer>,
    mut commands: Commands,
) {
    commands.insert_resource(FoamFieldAssets {
        shader: asset_server.load(FOAM_SIM_SHADER_PATH),
        placeholder: images.add(foam_image(1, FOAM_FORMAT, false)),
    });
    commands.insert_resource(FoamGridState {
        read: images.add(foam_image(FOAM_SIM_SIZE, FOAM_FORMAT, true)),
        write: images.add(foam_image(FOAM_SIM_SIZE, FOAM_FORMAT, true)),
        flow: images.add(foam_image(1, FLOW_FORMAT, false)),
        flow_field: WorldField::default(),
        offset: IVec2::ZERO,
        bounds_min: Vec2::ZERO,
        seeded: false,
    });
}

fn upload_foam_flow_field(
    baked: Option<Res<BakedWaterField>>,
    mut images: ResMut<Assets<Image>>,
    mut state: ResMut<FoamGridState>,
) {
    let Some(field) = baked else {
        return;
    };
    if !field.is_changed() {
        return;
    }
    let resolution = field.spec.resolution;
    let mut bytes = Vec::with_capacity((resolution as usize) * (resolution as usize) * 16);
    for texel in field.body_field_rgba() {
        for channel in texel {
            bytes.extend_from_slice(&channel.to_ne_bytes());
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        FLOW_FORMAT,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING;
    state.flow = images.add(image);
    let span = field.spec.bounds_max - field.spec.bounds_min;
    state.flow_field = WorldField {
        bounds_min: field.spec.bounds_min,
        inv_size: vec2(1.0 / span.x, 1.0 / span.y),
    };
}

pub fn foam_origin_cell(center: Vec2) -> IVec2 {
    let cell = (center / FOAM_SIM_TEXEL).floor();
    let half = (FOAM_SIM_SIZE / 2) as i32;
    IVec2::new(cell.x as i32 - half, cell.y as i32 - half)
}

fn sync_foam_inputs(
    time: Res<Time>,
    quality: Res<WaterQualityConfig>,
    sea: Res<SeaState>,
    viewer: Res<SeaViewer>,
    wakes: Res<WakeField>,
    assets: Res<FoamFieldAssets>,
    coastal: Option<Res<crate::simulation::obstacle::ObstacleField>>,
    obstacle_map: Option<Res<crate::simulation::obstacle::ObstacleMap>>,
    mut state: ResMut<FoamGridState>,
    mut inputs: ResMut<FoamSimInputs>,
) {
    let offset = foam_origin_cell(viewer.position.xz());
    let advance = if state.seeded {
        offset - state.offset
    } else {
        IVec2::ZERO
    };
    state.offset = offset;
    state.bounds_min = vec2(offset.x as f32, offset.y as f32) * FOAM_SIM_TEXEL;
    state.seeded = true;
    inputs.enabled = quality.foam_advected;
    inputs.shader = assets.shader.clone();
    inputs.read = state.read.clone();
    inputs.write = state.write.clone();
    inputs.flow = state.flow.clone();
    inputs.flow_field = state.flow_field;
    inputs.swells = sea.swells;
    inputs.wakes = wakes.set;
    inputs.bounds_min = state.bounds_min;
    inputs.offset = offset;
    inputs.advance = advance;
    inputs.time = time.elapsed_secs();
    inputs.dt = time.delta_secs().min(FOAM_MAX_DT);
    inputs.waterline = sea.sea_level + sea.effective_swash_amplitude();
    inputs.rocks = coastal.is_some();
    inputs.obstacle = obstacle_map
        .as_ref()
        .and_then(|map| map.0.as_ref())
        .map(|(_, handle)| handle.clone())
        .unwrap_or_else(|| assets.placeholder.clone());
    inputs.obstacle_field = coastal
        .as_deref()
        .map(|field| field.world_field())
        .unwrap_or_default();
    let pending = state.read.clone();
    state.read = state.write.clone();
    state.write = pending;
}

fn sync_foam_materials(
    assets: Res<FoamFieldAssets>,
    state: Res<FoamGridState>,
    inputs: Res<FoamSimInputs>,
    surface: Option<Res<WaterSurface>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    let Some(surface) = surface else {
        return;
    };
    let live = inputs.enabled;
    let map = if live {
        inputs.read.clone()
    } else {
        assets.placeholder.clone()
    };
    let span = FOAM_SIM_SIZE as f32 * FOAM_SIM_TEXEL;
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let extension = &mut material.extension;
        if extension.foam_advected != live || extension.foam_map != map {
            extension.foam_advected = live;
            extension.foam_map = map.clone();
            extension.foam_field = WorldField {
                bounds_min: state.bounds_min,
                inv_size: vec2(1.0 / span, 1.0 / span),
            };
        }
    }
}

fn step_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: "foam advect step".into(),
        entries: vec![
            uniform(0, FoamSimUniform::min_size().get()),
            uniform(1, SwellSet::min_size().get()),
            uniform(2, WakeSet::min_size().get()),
            uniform(3, WorldField::min_size().get()),
            sampled_2d_unfilterable(4),
            sampled_2d(5),
            storage_2d_write(6, FOAM_FORMAT),
            uniform(8, WorldField::min_size().get()),
            sampled_2d_unfilterable(9),
        ],
    }
}

fn clear_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: "foam advect clear".into(),
        entries: vec![
            uniform(0, FoamSimUniform::min_size().get()),
            storage_2d_write(7, FOAM_FORMAT),
        ],
    }
}

#[derive(Resource, Default)]
struct FoamSimGpu(Option<FoamSimPipes>);

struct FoamSimPipes {
    sim: Buffer,
    swells: Buffer,
    wakes: Buffer,
    flow_field: Buffer,
    obstacle_field: Buffer,
    step: CachedComputePipelineId,
    clear: CachedComputePipelineId,
}

fn advance_foam_field(
    inputs: Res<FoamSimInputs>,
    pipeline_cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    images: Res<RenderAssets<GpuImage>>,
    mut gpu: ResMut<FoamSimGpu>,
) {
    if !inputs.enabled || inputs.shader == Handle::default() {
        return;
    }
    let pipes = gpu.0.get_or_insert_with(|| {
        let buffer = |label: &str, size: u64| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        FoamSimPipes {
            sim: buffer("foam sim", FoamSimUniform::min_size().get()),
            swells: buffer("foam swells", SwellSet::min_size().get()),
            wakes: buffer("foam wakes", WakeSet::min_size().get()),
            flow_field: buffer("foam flow field", WorldField::min_size().get()),
            obstacle_field: buffer("foam obstacle field", WorldField::min_size().get()),
            step: queue_compute(
                &pipeline_cache,
                "foam_advect_step",
                inputs.shader.clone(),
                step_layout(),
                "foam_advect_step",
            ),
            clear: queue_compute(
                &pipeline_cache,
                "foam_clear_strips",
                inputs.shader.clone(),
                clear_layout(),
                "foam_clear_strips",
            ),
        }
    });

    let (Some(read), Some(write), Some(flow), Some(obstacle)) = (
        images.get(&inputs.read),
        images.get(&inputs.write),
        images.get(&inputs.flow),
        images.get(&inputs.obstacle),
    ) else {
        return;
    };
    let uniform = FoamSimUniform {
        bounds_min: inputs.bounds_min,
        size: FOAM_SIM_SIZE,
        waterline: inputs.waterline,
        offset: inputs.offset,
        advance: inputs.advance,
        texel: FOAM_SIM_TEXEL,
        dt: inputs.dt,
        decay: FOAM_DECAY,
        aeration_decay: FOAM_AERATION_DECAY,
        diffuse: FOAM_DIFFUSE,
        crest_gain: FOAM_CREST_GAIN,
        wake_gain: FOAM_WAKE_GAIN,
        river_gain: FOAM_RIVER_GAIN,
        time: inputs.time,
        edge_len: 0.0,
        rocks: f32::from(inputs.rocks),
    };
    queue.write_buffer(&pipes.sim, 0, &encode_uniform(&uniform));
    queue.write_buffer(&pipes.swells, 0, &encode_uniform(&inputs.swells));
    queue.write_buffer(&pipes.wakes, 0, &encode_uniform(&inputs.wakes));
    queue.write_buffer(&pipes.flow_field, 0, &encode_uniform(&inputs.flow_field));
    queue.write_buffer(&pipes.obstacle_field, 0, &encode_uniform(&inputs.obstacle_field));

    let groups = [groups_for(FOAM_SIM_SIZE, FOAM_WORKGROUP); 3];
    if inputs.advance != IVec2::ZERO {
        let layout = pipeline_cache.get_bind_group_layout(&clear_layout());
        let group = bind_group(
            &device,
            "foam clear",
            &layout,
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: pipes.sim.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: BindingResource::TextureView(&read.texture_view),
                },
            ],
        );
        if let Some(pipeline) = pipeline_cache.get_compute_pipeline(pipes.clear) {
            dispatch(&device, &queue, "foam clear", pipeline, &group, groups);
        }
    }
    let layout = pipeline_cache.get_bind_group_layout(&step_layout());
    let group = bind_group(
        &device,
        "foam advect",
        &layout,
        &[
            BindGroupEntry {
                binding: 0,
                resource: pipes.sim.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: pipes.swells.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: pipes.wakes.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: pipes.flow_field.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&flow.texture_view),
            },
            BindGroupEntry {
                binding: 5,
                resource: BindingResource::TextureView(&read.texture_view),
            },
            BindGroupEntry {
                binding: 6,
                resource: BindingResource::TextureView(&write.texture_view),
            },
            BindGroupEntry {
                binding: 8,
                resource: pipes.obstacle_field.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 9,
                resource: BindingResource::TextureView(&obstacle.texture_view),
            },
        ],
    );
    if let Some(pipeline) = pipeline_cache.get_compute_pipeline(pipes.step) {
        dispatch(&device, &queue, "foam advect", pipeline, &group, groups);
    }
}

#[cfg(test)]
mod tests {
    use bevy::ecs::system::RunSystemOnce;

    use super::*;

    fn foam_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<WaterMaterial>>()
            .init_resource::<SeaState>()
            .init_resource::<SeaViewer>()
            .init_resource::<WakeField>()
            .init_resource::<WaterQualityConfig>()
            .init_resource::<FoamSimInputs>()
            .insert_resource(FoamFieldAssets {
                shader: Handle::default(),
                placeholder: Handle::default(),
            });
        app
    }

    fn grid(images: &mut Assets<Image>) -> FoamGridState {
        FoamGridState {
            read: images.add(foam_image(2, FOAM_FORMAT, true)),
            write: images.add(foam_image(2, FOAM_FORMAT, true)),
            flow: images.add(foam_image(1, FLOW_FORMAT, false)),
            flow_field: WorldField::default(),
            offset: IVec2::ZERO,
            bounds_min: Vec2::ZERO,
            seeded: false,
        }
    }

    fn step(app: &mut App) {
        app.world_mut().run_system_once(
            |time: Res<Time>,
             quality: Res<WaterQualityConfig>,
             sea: Res<SeaState>,
             viewer: Res<SeaViewer>,
             wakes: Res<WakeField>,
             assets: Res<FoamFieldAssets>,
             coastal: Option<Res<crate::simulation::obstacle::ObstacleField>>,
             obstacle_map: Option<Res<crate::simulation::obstacle::ObstacleMap>>,
             state: ResMut<FoamGridState>,
             inputs: ResMut<FoamSimInputs>| {
                sync_foam_inputs(
                    time, quality, sea, viewer, wakes, assets, coastal, obstacle_map, state,
                    inputs,
                )
            },
        )
        .unwrap();
    }

    fn sync_materials(app: &mut App) {
        app.world_mut().run_system_once(
            |assets: Res<FoamFieldAssets>,
             state: Res<FoamGridState>,
             inputs: Res<FoamSimInputs>,
             surface: Option<Res<WaterSurface>>,
              materials: ResMut<Assets<WaterMaterial>>| {
                sync_foam_materials(assets, state, inputs, surface, materials)
            },
        )
        .unwrap();
    }

    fn seeded_app() -> App {
        let mut app = foam_app();
        let state = {
            let world = app.world_mut();
            let mut images = world.resource_mut::<Assets<Image>>();
            grid(&mut images)
        };
        app.insert_resource(state);
        app
    }

    #[test]
    fn the_grid_snaps_to_the_viewer_at_texel_grain() {
        let at = foam_origin_cell(vec2(12.4, -7.9));
        let bounds = vec2(at.x as f32, at.y as f32) * FOAM_SIM_TEXEL;
        assert!(vec2(12.4, -7.9).cmpge(bounds).all());
        assert!(vec2(12.4, -7.9).cmplt(bounds + Vec2::splat(FOAM_SIM_SIZE as f32 * FOAM_SIM_TEXEL)).all());
        assert_eq!(
            foam_origin_cell(vec2(12.2, -7.9)),
            foam_origin_cell(vec2(12.4, -7.9)),
            "a sub-texel move must not shift the grid"
        );
    }

    #[test]
    fn the_field_swaps_after_each_step() {
        let mut app = seeded_app();
        let (first_read, first_write) = {
            let state = app.world().resource::<FoamGridState>();
            (state.read.clone(), state.write.clone())
        };
        step(&mut app);
        let inputs = app.world().resource::<FoamSimInputs>();
        assert_eq!(inputs.read, first_read);
        assert_eq!(inputs.write, first_write);
        assert_eq!(inputs.advance, IVec2::ZERO, "the first step must not clear strips");
        step(&mut app);
        let inputs = app.world().resource::<FoamSimInputs>();
        assert_eq!(inputs.read, first_write, "the step must read what it wrote last frame");
        assert_eq!(inputs.write, first_read);
    }

    #[test]
    fn a_moving_viewer_advances_the_grid() {
        let mut app = seeded_app();
        step(&mut app);
        app.world_mut().resource_mut::<SeaViewer>().position =
            vec3(FOAM_SIM_TEXEL * 3.0, 0.0, -FOAM_SIM_TEXEL * 2.0);
        step(&mut app);
        let inputs = app.world().resource::<FoamSimInputs>();
        assert_eq!(inputs.advance, IVec2::new(3, -2));
        let origin = foam_origin_cell(vec3(FOAM_SIM_TEXEL * 3.0, 0.0, -FOAM_SIM_TEXEL * 2.0).xz());
        assert_eq!(
            inputs.bounds_min,
            vec2(origin.x as f32, origin.y as f32) * FOAM_SIM_TEXEL
        );
    }

    #[test]
    fn the_material_only_reads_the_field_on_tiers_that_advect_it() {
        let mut app = seeded_app();
        let material = app
            .world_mut()
            .resource_mut::<Assets<WaterMaterial>>()
            .add(WaterMaterial::default());
        app.insert_resource(WaterSurface {
            material: material.clone(),
        });
        step(&mut app);
        sync_materials(&mut app);
        let extension = &app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&material)
            .unwrap()
            .extension;
        assert!(extension.foam_advected, "the console tier advects foam");
        assert_eq!(extension.foam_field.inv_size.x, 1.0 / (FOAM_SIM_SIZE as f32 * FOAM_SIM_TEXEL));
        app.world_mut().resource_mut::<WaterQualityConfig>().foam_advected = false;
        step(&mut app);
        sync_materials(&mut app);
        let extension = &app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&material)
            .unwrap()
            .extension;
        assert!(
            !extension.foam_advected,
            "a tier without advected foam must compile the read out"
        );
    }

    #[test]
    fn the_sim_is_told_where_the_waterline_rests() {
        let mut app = seeded_app();
        app.world_mut().resource_mut::<SeaState>().sea_level = 0.75;
        step(&mut app);
        let expected = {
            let sea = app.world().resource::<SeaState>();
            sea.sea_level + sea.effective_swash_amplitude()
        };
        let inputs = app.world().resource::<FoamSimInputs>();
        assert!(
            (inputs.waterline - expected).abs() < 1.0e-6,
            "rocks only foam where the sea reaches them, so the sim needs the waterline"
        );
    }

    #[test]
    fn the_baked_river_flow_uploads_as_a_world_field() {
        let mut app = seeded_app();
        let field = crate::bodies::bake::bake_water_field(
            crate::bodies::bake::WaterBakeSpec::new(Vec2::ZERO, Vec2::splat(100.0), 51),
            &[crate::bodies::bake::RiverSpline::straight(
                crate::bodies::WaterBodyId(3),
                vec2(0.0, 50.0),
                vec2(100.0, 50.0),
                8.0,
                2.0,
                10.0,
                0.0,
            )],
            &[],
        );
        app.insert_resource(field);
        app.world_mut().run_system_once(
            |baked: Option<Res<BakedWaterField>>,
             images: ResMut<Assets<Image>>,
             state: ResMut<FoamGridState>| {
                upload_foam_flow_field(baked, images, state)
            },
        )
        .unwrap();
        let state = app.world().resource::<FoamGridState>();
        let image = app.world().resource::<Assets<Image>>().get(&state.flow).unwrap();
        assert_eq!(image.width(), 51);
        assert_eq!(image.texture_descriptor.format, FLOW_FORMAT);
        assert_eq!(state.flow_field.bounds_min, Vec2::ZERO);
        assert!((state.flow_field.inv_size.x - 0.01).abs() < 1.0e-6);
    }
}
