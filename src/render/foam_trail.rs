use std::collections::HashMap;

use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
        render_asset::RenderAssets,
        render_resource::{
            BindGroup, BindGroupEntry, BindGroupLayoutDescriptor, BindingResource, Buffer,
            CachedComputePipelineId, Extent3d, PipelineCache, ShaderType, TextureDimension,
            TextureFormat, TextureUsages,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
    },
    shader::Shader,
};

use bevy_shader_kit::WorldField;
use bevy_shader_kit::compute::{
    begin_encoder, begin_pass, bind_group, dispatch_into, encode_uniform, groups_for,
    queue_compute, sampled_2d_unfilterable, storage_2d_write, uniform, uniform_buffer,
};

use crate::boat::{Boat, HULL_LENGTH};
use crate::buoyancy::{BuoyancyWaterSamples, Buoyant};
use crate::ocean::forcing::SurfaceForcing;
use crate::ocean::quality::WaterQualityConfig;
use crate::render::surface_wave::{
    SurfaceWaveGrid, SurfaceWaveUniform, WAVE_GRID_FADE, WAVE_GRID_WORKGROUP,
};
use crate::render::splash::{ProbeTracks, hull_splash};
use crate::simulation::scalar_placeholder_image;
use crate::simulation::{scalar_field_image, write_scalar_field};
use crate::{WaterMaterial, WaterSurface};

pub const FOAM_TRAIL_SHADER_PATH: &str = "embedded://world_water/shaders/water/foam_trail.wesl";

pub const FOAM_TRAIL_LIFETIME: f32 = 20.0;
pub const FOAM_TRAIL_DIFFUSIVITY: f32 = 0.35;
pub const FOAM_TRAIL_SPONGE: f32 = 12.0;
pub const FOAM_TRAIL_STEEP_MIN: f32 = 0.18;
pub const FOAM_TRAIL_STEEP_MAX: f32 = 0.55;
pub const FOAM_TRAIL_STEEP_SCALE: f32 = 0.5;
pub const FOAM_TRAIL_SURF_DEPTH: f32 = 1.4;
pub const FOAM_TRAIL_SURF_GAIN: f32 = 1.2;
pub const FOAM_TRAIL_GAIN: f32 = 1.0;
pub const FOAM_TRAIL_WIND_DRIFT: f32 = 0.04;

const STERN_FOAM_PER_SPEED: f32 = 0.5;
const STERN_FOAM_RADIUS: f32 = 1.6;
const HULL_FOAM_PER_SPEED: f32 = 0.12;
const HULL_FOAM_RADIUS: f32 = 0.9;
const HULL_FOAM_NODES: usize = 5;
const FOAM_TRAIL_SPLASH_GAIN: f32 = 3.0;
const MAX_FOAM_DT: f32 = 0.1;
const STABLE_DIFFUSION: f32 = 0.24;

const FOAM_FORMAT: TextureFormat = TextureFormat::R16Float;
const LABEL: &str = "foam_trail";

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct FoamTrailUniform {
    pub texel: f32,
    pub time_step: f32,
    pub decay: f32,
    pub diffusion: f32,
    pub steep_min: f32,
    pub steep_max: f32,
    pub steep_scale: f32,
    pub surf_gain: f32,
    pub surf_depth: f32,
    pub water_height: f32,
    pub drift: Vec2,
    pub size: u32,
    pub offset_x: i32,
    pub offset_y: i32,
    pub sponge: f32,
    pub velocity_size: u32,
}

pub fn foam_decay(dt: f32) -> f32 {
    (-dt / FOAM_TRAIL_LIFETIME).exp()
}

pub fn foam_diffusion(dt: f32) -> f32 {
    (FOAM_TRAIL_DIFFUSIVITY * dt).min(STABLE_DIFFUSION)
}

#[derive(Resource)]
pub struct FoamTrailGrid {
    pub enabled: bool,
    pub size: usize,
    pub gain: f32,
    pub fade: f32,
    pub offset: IVec2,
    pub texel: f32,
    pub time_step: f32,
    pub drift: Vec2,
    pub water_height: f32,
    pub field: Handle<Image>,
    pub generated: Handle<Image>,
    pub advected: Handle<Image>,
    pub source: Handle<Image>,
    pub wave: Handle<Image>,
    pub velocity: Handle<Image>,
    pub terrain: Handle<Image>,
    pub terrain_field: WorldField,
    source_data: Vec<f32>,
}

impl Default for FoamTrailGrid {
    fn default() -> Self {
        Self {
            enabled: false,
            size: 0,
            gain: FOAM_TRAIL_GAIN,
            fade: WAVE_GRID_FADE,
            offset: IVec2::ZERO,
            texel: 0.0,
            time_step: 0.0,
            drift: Vec2::ZERO,
            water_height: 0.0,
            field: default(),
            generated: default(),
            advected: default(),
            source: default(),
            wave: default(),
            velocity: default(),
            terrain: default(),
            terrain_field: WorldField::default(),
            source_data: Vec::new(),
        }
    }
}

impl FoamTrailGrid {
    pub fn bounds_min(&self) -> Vec2 {
        self.offset.as_vec2() * self.texel
    }

    pub fn rebuild(&mut self, size: usize, images: &mut Assets<Image>) {
        self.size = size;
        self.enabled = true;
        self.offset = IVec2::ZERO;
        self.texel = 0.0;
        self.source_data = vec![0.0; size * size];
        self.field = images.add(foam_trail_image(size));
        self.generated = images.add(foam_trail_image(size));
        self.advected = images.add(foam_trail_image(size));
        self.source = images.add(scalar_field_image(
            UVec2::splat(size as u32),
            &self.source_data,
        ));
        self.velocity = scalar_placeholder_image(images, 0.0);
    }

    pub fn clear_source(&mut self) {
        self.source_data.iter_mut().for_each(|value| *value = 0.0);
    }

    pub fn splat(&mut self, world: Vec2, radius: f32, amount: f32) {
        if self.size == 0 || amount <= 0.0 || radius <= 0.0 || self.texel <= 0.0 {
            return;
        }
        let centre = (world / self.texel - Vec2::splat(0.5)).round().as_ivec2();
        let reach = (radius / self.texel).ceil() as i32;
        let size = self.size as i32;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let distance = vec2(dx as f32, dy as f32).length() * self.texel;
                if distance > radius {
                    continue;
                }
                let falloff = 1.0 - distance / radius;
                let cell = centre + IVec2::new(dx, dy);
                let x = cell.x.rem_euclid(size) as usize;
                let y = cell.y.rem_euclid(size) as usize;
                let index = y * self.size + x;
                self.source_data[index] = (self.source_data[index] + amount * falloff).min(1.0);
            }
        }
    }

    pub fn trail_uniform(&self) -> FoamTrailUniform {
        FoamTrailUniform {
            texel: self.texel,
            time_step: self.time_step,
            decay: foam_decay(self.time_step),
            diffusion: foam_diffusion(self.time_step),
            steep_min: FOAM_TRAIL_STEEP_MIN,
            steep_max: FOAM_TRAIL_STEEP_MAX,
            steep_scale: FOAM_TRAIL_STEEP_SCALE,
            surf_gain: FOAM_TRAIL_SURF_GAIN,
            surf_depth: FOAM_TRAIL_SURF_DEPTH,
            water_height: self.water_height,
            drift: self.drift,
            size: self.size as u32,
            offset_x: self.offset.x,
            offset_y: self.offset.y,
            sponge: FOAM_TRAIL_SPONGE,
            velocity_size: 1,
        }
    }

    pub fn material_uniform(&self) -> SurfaceWaveUniform {
        if self.size == 0 || !self.enabled {
            return SurfaceWaveUniform::default();
        }
        SurfaceWaveUniform {
            bounds_min: self.bounds_min(),
            texel: self.texel,
            size: self.size as f32,
            gain: self.gain,
            fade: self.fade,
        }
    }
}

fn foam_trail_image(size: usize) -> Image {
    let mut image = Image::new(
        Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0u8; size * size * 2],
        FOAM_FORMAT,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage |=
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    image
}

fn prepare_foam_trail(
    quality: Option<Res<WaterQualityConfig>>,
    wave: Res<SurfaceWaveGrid>,
    mut grid: ResMut<FoamTrailGrid>,
    mut images: ResMut<Assets<Image>>,
) {
    let wanted = quality.is_some_and(|quality| quality.foam_advected) && wave.size > 0;
    if !wanted {
        grid.enabled = false;
        grid.size = 0;
        return;
    }
    if grid.size != wave.size {
        grid.rebuild(wave.size, &mut images);
    }
    grid.enabled = true;
}

fn follow_foam_trail_window(
    forcing: Res<SurfaceForcing>,
    wave: Res<SurfaceWaveGrid>,
    mut grid: ResMut<FoamTrailGrid>,
) {
    if grid.size == 0 {
        return;
    }
    grid.offset = wave.offset;
    grid.texel = wave.texel();
    grid.water_height = wave.water_height;
    grid.wave = wave.prev.clone();
    grid.terrain = wave.terrain.clone();
    grid.terrain_field = wave.terrain_field;
    grid.drift = forcing.wind_stress() * FOAM_TRAIL_WIND_DRIFT;
}

fn stamp_foam_trails(
    time: Res<Time>,
    mut grid: ResMut<FoamTrailGrid>,
    mut images: ResMut<Assets<Image>>,
    boats: Query<(Entity, &Transform, Option<&Buoyant>, Option<&BuoyancyWaterSamples>), With<Boat>>,
    mut hull_history: Local<HashMap<Entity, Vec2>>,
    mut splash_history: Local<ProbeTracks>,
) {
    if grid.size == 0 {
        return;
    }
    let dt = time.delta_secs().min(MAX_FOAM_DT);
    grid.time_step = dt;
    grid.clear_source();
    if dt <= 0.0 {
        return;
    }
    for (entity, transform, buoyant, samples) in &boats {
        let at = transform.translation;
        let Some(previous) = hull_history.insert(entity, at.xz()) else {
            continue;
        };
        let speed = previous.distance(at.xz()) / dt;
        let forward = (transform.rotation * Vec3::Z).xz();
        let bow = at.xz() + forward * (HULL_LENGTH * 0.5);
        let stern = at.xz() - forward * (HULL_LENGTH * 0.5);
        if speed > 0.05 {
            grid.splat(stern, STERN_FOAM_RADIUS, speed * STERN_FOAM_PER_SPEED * dt);
            for node in 0..HULL_FOAM_NODES {
                let along = node as f32 / (HULL_FOAM_NODES - 1) as f32;
                grid.splat(
                    stern.lerp(bow, along),
                    HULL_FOAM_RADIUS,
                    speed * HULL_FOAM_PER_SPEED * dt,
                );
            }
        }
        if let (Some(buoyant), Some(samples)) = (buoyant, samples) {
            let slaps = hull_splash(
                &mut splash_history,
                entity,
                buoyant,
                samples,
                at,
                transform.rotation,
                dt,
            );
            for splash in slaps {
                grid.splat(
                    splash.at,
                    STERN_FOAM_RADIUS,
                    splash.speed * FOAM_TRAIL_SPLASH_GAIN * dt,
                );
            }
        }
    }
    if let Some(mut image) = images.get_mut(&grid.source) {
        write_scalar_field(&mut image, &grid.source_data);
    }
}

fn sync_foam_trail_material(
    surface: Option<Res<WaterSurface>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    grid: Res<FoamTrailGrid>,
) {
    let Some(surface) = surface else {
        return;
    };
    let field = grid.material_uniform();
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let extension = &mut material.extension;
        if extension.foam_advected != grid.field {
            extension.foam_advected = grid.field.clone();
        }
        if extension.foam_advected_field != field {
            extension.foam_advected_field = field;
        }
    }
}

#[derive(Resource)]
struct FoamTrailShader(Handle<Shader>);

#[derive(Resource, Default, Clone)]
struct ExtractedFoamTrail {
    ready: bool,
    shader: Option<Handle<Shader>>,
    trail: FoamTrailUniform,
    terrain_field: WorldField,
    field: Handle<Image>,
    generated: Handle<Image>,
    advected: Handle<Image>,
    source: Handle<Image>,
    wave: Handle<Image>,
    velocity: Handle<Image>,
    terrain: Handle<Image>,
}

fn extract_foam_trail(
    grid: Extract<Res<FoamTrailGrid>>,
    shader: Extract<Res<FoamTrailShader>>,
    mut extracted: ResMut<ExtractedFoamTrail>,
) {
    extracted.ready = grid.enabled && grid.size > 0 && grid.texel > 0.0;
    extracted.shader = Some(shader.0.clone());
    extracted.trail = grid.trail_uniform();
    extracted.terrain_field = grid.terrain_field;
    extracted.field = grid.field.clone();
    extracted.generated = grid.generated.clone();
    extracted.advected = grid.advected.clone();
    extracted.source = grid.source.clone();
    extracted.wave = grid.wave.clone();
    extracted.velocity = grid.velocity.clone();
    extracted.terrain = grid.terrain.clone();
}

fn layout_generate() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, FoamTrailUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            storage_2d_write(2, FOAM_FORMAT),
            sampled_2d_unfilterable(3),
            sampled_2d_unfilterable(4),
            sampled_2d_unfilterable(6),
            uniform(7, WorldField::min_size().get()),
        ],
    }
}

fn layout_advect() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, FoamTrailUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            storage_2d_write(2, FOAM_FORMAT),
            sampled_2d_unfilterable(4),
            sampled_2d_unfilterable(5),
        ],
    }
}

fn layout_diffuse() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, FoamTrailUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            storage_2d_write(2, FOAM_FORMAT),
        ],
    }
}

#[derive(Default)]
struct StagedUniform {
    buffer: Option<Buffer>,
    bytes: Vec<u8>,
}

impl StagedUniform {
    fn sync<T>(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        label: &'static str,
        value: &T,
    ) where
        T: ShaderType + bevy::render::render_resource::encase::internal::WriteInto,
    {
        let bytes = encode_uniform(value);
        let Some(buffer) = self.buffer.as_ref() else {
            self.buffer = Some(uniform_buffer(device, queue, label, &bytes));
            self.bytes = bytes;
            return;
        };
        if bytes != self.bytes {
            queue.write_buffer(buffer, 0, &bytes);
            self.bytes = bytes;
        }
    }

    fn resource(&self) -> Option<BindingResource<'_>> {
        Some(self.buffer.as_ref()?.as_entire_binding().into())
    }
}

#[derive(Default)]
struct BoundTrail {
    field: Handle<Image>,
    generated: Handle<Image>,
    advected: Handle<Image>,
    source: Handle<Image>,
    wave: Handle<Image>,
    velocity: Handle<Image>,
    terrain: Handle<Image>,
}

struct TrailViews<'a> {
    field: &'a GpuImage,
    generated: &'a GpuImage,
    advected: &'a GpuImage,
    source: &'a GpuImage,
    wave: &'a GpuImage,
    velocity: &'a GpuImage,
    terrain: &'a GpuImage,
}

#[derive(Resource, Default)]
struct FoamTrailGpuState {
    pipelines: Option<[CachedComputePipelineId; 3]>,
    trail: StagedUniform,
    terrain_field: StagedUniform,
    bind_groups: Option<[BindGroup; 3]>,
    bound: Option<BoundTrail>,
}

fn build_bind_groups(
    device: &RenderDevice,
    pipeline_cache: &PipelineCache,
    state: &FoamTrailGpuState,
    views: &TrailViews,
) -> [BindGroup; 3] {
    let trail = || state.trail.resource().expect("foam trail uniform staged");
    let field_uniform = || state
        .terrain_field
        .resource()
        .expect("terrain field staged");
    let field = || BindingResource::TextureView(&views.field.texture_view);
    let generated = || BindingResource::TextureView(&views.generated.texture_view);
    let advected = || BindingResource::TextureView(&views.advected.texture_view);
    let source = || BindingResource::TextureView(&views.source.texture_view);
    let wave = || BindingResource::TextureView(&views.wave.texture_view);
    let velocity = || BindingResource::TextureView(&views.velocity.texture_view);
    let terrain = || BindingResource::TextureView(&views.terrain.texture_view);

    let generate_layout = pipeline_cache.get_bind_group_layout(&layout_generate());
    let generate = bind_group(
        device,
        LABEL,
        &generate_layout,
        &[
            BindGroupEntry {
                binding: 0,
                resource: trail(),
            },
            BindGroupEntry {
                binding: 1,
                resource: field(),
            },
            BindGroupEntry {
                binding: 2,
                resource: generated(),
            },
            BindGroupEntry {
                binding: 3,
                resource: source(),
            },
            BindGroupEntry {
                binding: 4,
                resource: wave(),
            },
            BindGroupEntry {
                binding: 6,
                resource: terrain(),
            },
            BindGroupEntry {
                binding: 7,
                resource: field_uniform(),
            },
        ],
    );
    let advect_layout = pipeline_cache.get_bind_group_layout(&layout_advect());
    let advect = bind_group(
        device,
        LABEL,
        &advect_layout,
        &[
            BindGroupEntry {
                binding: 0,
                resource: trail(),
            },
            BindGroupEntry {
                binding: 1,
                resource: generated(),
            },
            BindGroupEntry {
                binding: 2,
                resource: advected(),
            },
            BindGroupEntry {
                binding: 4,
                resource: wave(),
            },
            BindGroupEntry {
                binding: 5,
                resource: velocity(),
            },
        ],
    );
    let diffuse_layout = pipeline_cache.get_bind_group_layout(&layout_diffuse());
    let diffuse = bind_group(
        device,
        LABEL,
        &diffuse_layout,
        &[
            BindGroupEntry {
                binding: 0,
                resource: trail(),
            },
            BindGroupEntry {
                binding: 1,
                resource: advected(),
            },
            BindGroupEntry {
                binding: 2,
                resource: field(),
            },
        ],
    );
    [generate, advect, diffuse]
}

fn run_foam_trail(
    mut state: ResMut<FoamTrailGpuState>,
    data: Res<ExtractedFoamTrail>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if !data.ready {
        return;
    }
    if state.pipelines.is_none() {
        let Some(shader) = data.shader.clone() else {
            return;
        };
        state.pipelines = Some([
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader.clone(),
                layout_generate(),
                "foam_trail_generate",
            ),
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader.clone(),
                layout_advect(),
                "foam_trail_advect",
            ),
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader,
                layout_diffuse(),
                "foam_trail_diffuse",
            ),
        ]);
    }
    let Some(ids) = state.pipelines else {
        return;
    };
    let [Some(generated), Some(carried), Some(spread)] =
        ids.map(|id| pipeline_cache.get_compute_pipeline(id))
    else {
        return;
    };
    let pipelines = [generated, carried, spread];
    let (
        Some(field),
        Some(generated),
        Some(advected),
        Some(source),
        Some(wave),
        Some(velocity),
        Some(terrain),
    ) = (
        images.get(&data.field),
        images.get(&data.generated),
        images.get(&data.advected),
        images.get(&data.source),
        images.get(&data.wave),
        images.get(&data.velocity),
        images.get(&data.terrain),
    ) else {
        return;
    };
    let views = TrailViews {
        field,
        generated,
        advected,
        source,
        wave,
        velocity,
        terrain,
    };

    state
        .trail
        .sync(&device, &queue, "foam_trail", &data.trail);
    state
        .terrain_field
        .sync(&device, &queue, "foam_terrain_field", &data.terrain_field);

    let rebound = state.bound.as_ref().is_none_or(|bound| {
        bound.field != data.field
            || bound.generated != data.generated
            || bound.advected != data.advected
            || bound.source != data.source
            || bound.wave != data.wave
            || bound.velocity != data.velocity
            || bound.terrain != data.terrain
    });
    if rebound || state.bind_groups.is_none() {
        let groups = build_bind_groups(&device, &pipeline_cache, &state, &views);
        state.bind_groups = Some(groups);
        state.bound = Some(BoundTrail {
            field: data.field.clone(),
            generated: data.generated.clone(),
            advected: data.advected.clone(),
            source: data.source.clone(),
            wave: data.wave.clone(),
            velocity: data.velocity.clone(),
            terrain: data.terrain.clone(),
        });
    }
    let Some(bind_groups) = state.bind_groups.as_ref() else {
        return;
    };
    let groups = [groups_for(data.trail.size, WAVE_GRID_WORKGROUP), 1, 1];

    let mut whipped = begin_encoder(&device, LABEL);
    {
        let mut pass = begin_pass(&mut whipped, LABEL);
        dispatch_into(&mut pass, pipelines[0], &bind_groups[0], groups);
    }
    let mut carried = begin_encoder(&device, LABEL);
    {
        let mut pass = begin_pass(&mut carried, LABEL);
        dispatch_into(&mut pass, pipelines[1], &bind_groups[1], groups);
    }
    let mut spread = begin_encoder(&device, LABEL);
    {
        let mut pass = begin_pass(&mut spread, LABEL);
        dispatch_into(&mut pass, pipelines[2], &bind_groups[2], groups);
    }
    queue.submit([whipped.finish(), carried.finish(), spread.finish()]);
}

pub struct FoamTrailGpuPlugin;

impl Plugin for FoamTrailGpuPlugin {
    fn build(&self, app: &mut App) {
        let shader = app
            .world()
            .resource::<AssetServer>()
            .load(FOAM_TRAIL_SHADER_PATH);
        app.insert_resource(FoamTrailShader(shader))
            .init_resource::<FoamTrailGrid>()
            .add_systems(
                Update,
                (
                    prepare_foam_trail,
                    follow_foam_trail_window,
                    stamp_foam_trails,
                    sync_foam_trail_material,
                )
                    .chain(),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<FoamTrailGpuState>()
            .init_resource::<ExtractedFoamTrail>()
            .add_systems(ExtractSchedule, extract_foam_trail)
            .add_systems(
                Render,
                run_foam_trail.in_set(RenderSystems::PrepareResources),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::render::render_resource::BindingType;

    fn sampled(layout: &BindGroupLayoutDescriptor) -> Vec<u32> {
        layout
            .entries
            .iter()
            .filter(|entry| matches!(entry.ty, BindingType::Texture { .. }))
            .map(|entry| entry.binding)
            .collect()
    }

    fn written(layout: &BindGroupLayoutDescriptor) -> Vec<u32> {
        layout
            .entries
            .iter()
            .filter(|entry| matches!(entry.ty, BindingType::StorageTexture { .. }))
            .map(|entry| entry.binding)
            .collect()
    }

    #[test]
    fn the_trail_uniform_matches_the_shader_layout() {
        assert_eq!(FoamTrailUniform::min_size().get(), 72);
        let source = include_str!("../shaders/water/foam_trail.wesl");
        for field in [
            "texel:",
            "time_step:",
            "decay:",
            "diffusion:",
            "steep_min:",
            "steep_max:",
            "steep_scale:",
            "surf_gain:",
            "surf_depth:",
            "water_height:",
            "drift:",
            "size:",
            "offset_x:",
            "offset_y:",
            "sponge:",
            "velocity_size:",
        ] {
            assert!(
                source.contains(field),
                "foam_trail.wesl is missing the `{field}` field"
            );
        }
        for entry in [
            "fn foam_trail_generate",
            "fn foam_trail_advect",
            "fn foam_trail_diffuse",
        ] {
            assert!(source.contains(entry), "foam_trail.wesl is missing `{entry}`");
        }
    }

    #[test]
    fn the_trail_decays_on_a_timer_not_a_frame_count() {
        let at_sixty = foam_decay(1.0 / 60.0).powi(60);
        let at_thirty = foam_decay(1.0 / 30.0).powi(30);
        assert!(
            (at_sixty - at_thirty).abs() < 1.0e-4,
            "a second of decay must be the same at any frame rate: {at_sixty} vs {at_thirty}"
        );
        let held = foam_decay(1.0);
        assert!(
            held > 0.9 && held < 0.96,
            "a second should barely touch the foam while a lifetime clears it: {held}"
        );
    }

    #[test]
    fn diffusion_stays_stable_when_a_frame_stalls() {
        assert!(foam_diffusion(1.0 / 60.0) < STABLE_DIFFUSION);
        assert_eq!(foam_diffusion(4.0), STABLE_DIFFUSION);
    }

    #[test]
    fn a_splat_lands_on_the_texture_cell_of_its_world_position() {
        let mut images = Assets::<Image>::default();
        let mut grid = FoamTrailGrid::default();
        grid.rebuild(16, &mut images);
        grid.offset = IVec2::new(40, -40);
        grid.texel = 1.0;
        let world = vec2(1.0, -1.0);
        grid.splat(world, grid.texel * 0.4, 1.0);
        let cell = (world / grid.texel - Vec2::splat(0.5)).round().as_ivec2();
        let x = cell.x.rem_euclid(16) as usize;
        let y = cell.y.rem_euclid(16) as usize;
        assert!(grid.source_data[y * 16 + x] > 0.9);
    }

    #[test]
    fn a_splat_across_the_seam_wraps_around_the_torus() {
        let mut images = Assets::<Image>::default();
        let mut grid = FoamTrailGrid::default();
        grid.rebuild(16, &mut images);
        grid.texel = 1.0;
        grid.splat(vec2(16.5, 8.5), 1.6, 1.0);
        assert!(grid.source_data[8 * 16] > 0.0);
        assert!(grid.source_data[8 * 16 + 15] > 0.0);
    }

    #[test]
    fn no_stage_writes_a_texture_it_also_reads() {
        for layout in [layout_generate(), layout_advect(), layout_diffuse()] {
            let written = written(&layout);
            assert_eq!(written, vec![2], "one output per stage");
            for binding in &written {
                assert!(!sampled(&layout).contains(binding));
            }
        }
    }

    #[test]
    fn the_material_reads_the_trail_in_absolute_texture_cells() {
        let grid = include_str!("../shaders/water/foam_grid.wesl");
        assert!(grid.contains("world_xz / foam_advected_field.texel - vec2<f32>(0.5)"));
        assert!(grid.contains("@binding(123)"));
        assert!(grid.contains("@binding(124)"));
    }

    #[test]
    fn a_disabled_trail_never_lets_the_shaders_sample() {
        assert_eq!(
            FoamTrailGrid::default().material_uniform(),
            SurfaceWaveUniform::default()
        );
    }
}
