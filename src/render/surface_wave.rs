use std::f32::consts::PI;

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
    queue_compute, sampled_2d_unfilterable, storage_2d_read_write, storage_2d_write, uniform,
    uniform_buffer,
};

use crate::boat::{Boat, HULL_BEAM, HULL_LENGTH};
use crate::buoyancy::{BuoyancyWaterSamples, Buoyant};
use crate::ocean::forcing::{SurfaceForcing, next_unit};
use crate::ocean::quality::WaterQualityConfig;
use crate::render::hull_speed::HullSpeedHistory;
use crate::render::splash::{ProbeTracks, hull_splash};
use crate::simulation::SurfaceWaveParams;
use crate::simulation::write_scalar_field;
use crate::{SeaState, SeaViewer, WaterMaterial, WaterSurface};

pub const SURFACE_WAVE_SHADER_PATH: &str =
    "embedded://world_water/shaders/water/surface_wave.wesl";

pub const WAVE_GRID_DOMAIN: f32 = 96.0;
pub const WAVE_GRID_SPONGE: f32 = 10.0;
pub const WAVE_GRID_SPONGE_DAMP: f32 = 0.85;
pub const WAVE_GRID_FADE: f32 = 0.15;
pub const WAVE_GRID_WORKGROUP: u32 = 8;

const BOW_STAMP_PER_SPEED: f32 = 0.075;
const BOW_STAMP_RADIUS: f32 = 1.2;
const STERN_STAMP_SHARE: f32 = 0.8;
const SPLASH_STAMP_PER_SPEED: f32 = 0.3;
const SPLASH_RADIUS: f32 = 1.6;
const RAIN_DROP_STRENGTH: f32 = 0.015;
const RAIN_DROP_RADIUS: f32 = 0.35;
const RAIN_DROPS_PER_FRAME: u32 = 64;
const MAX_OBSTACLES: usize = 16;

#[derive(Component)]
pub struct WaveObstacle {
    pub radius: f32,
}

const FORMAT: TextureFormat = TextureFormat::R32Float;
const LABEL: &str = "surface_wave";

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SurfaceWaveSimUniform {
    pub alpha: f32,
    pub beta: f32,
    pub damping: f32,
    pub size: u32,
    pub toroidal: u32,
    pub sponge: f32,
    pub offset_x: i32,
    pub offset_y: i32,
    pub advance_x: i32,
    pub advance_y: i32,
    pub texel: f32,
    pub water_height: f32,
    pub sponge_damp: f32,
    pub obstacle_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SurfaceWaveObstacles {
    pub discs: [Vec4; MAX_OBSTACLES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct SurfaceWaveUniform {
    pub bounds_min: Vec2,
    pub texel: f32,
    pub size: f32,
    pub gain: f32,
    pub fade: f32,
}

#[derive(Resource)]
pub struct SurfaceWaveGrid {
    pub enabled: bool,
    pub size: usize,
    pub domain: f32,
    pub params: SurfaceWaveParams,
    pub sponge: f32,
    pub sponge_damp: f32,
    pub gain: f32,
    pub fade: f32,
    pub offset: IVec2,
    pub advance: IVec2,
    pub prev: Handle<Image>,
    pub older: Handle<Image>,
    pub next: Handle<Image>,
    pub boundary: Handle<Image>,
    pub impulse: Handle<Image>,
    pub terrain: Handle<Image>,
    pub terrain_field: WorldField,
    pub water_height: f32,
    pub obstacles: [Vec4; MAX_OBSTACLES],
    pub obstacle_count: u32,
    impulse_data: Vec<f32>,
    impulse_dirty: bool,
    rng: u32,
    needs_clear: bool,
}

impl Default for SurfaceWaveGrid {
    fn default() -> Self {
        Self {
            enabled: false,
            size: 0,
            domain: WAVE_GRID_DOMAIN,
            params: SurfaceWaveParams::default(),
            sponge: WAVE_GRID_SPONGE,
            sponge_damp: WAVE_GRID_SPONGE_DAMP,
            gain: 1.0,
            fade: WAVE_GRID_FADE,
            offset: IVec2::ZERO,
            advance: IVec2::ZERO,
            prev: default(),
            older: default(),
            next: default(),
            boundary: default(),
            impulse: default(),
            terrain: default(),
            terrain_field: WorldField::default(),
            water_height: 0.0,
            obstacles: [Vec4::ZERO; MAX_OBSTACLES],
            obstacle_count: 0,
            impulse_data: Vec::new(),
            impulse_dirty: false,
            rng: 0x9E37_79B9,
            needs_clear: false,
        }
    }
}

impl SurfaceWaveGrid {
    pub fn texel(&self) -> f32 {
        if self.size == 0 {
            return 0.0;
        }
        self.domain / self.size as f32
    }

    pub fn bounds_min(&self) -> Vec2 {
        self.offset.as_vec2() * self.texel()
    }

    pub fn covers(&self, world: Vec2) -> bool {
        if self.size == 0 {
            return false;
        }
        let at = world - self.bounds_min();
        at.x >= 0.0 && at.y >= 0.0 && at.x <= self.domain && at.y <= self.domain
    }

    pub fn rebuild(&mut self, size: usize, images: &mut Assets<Image>) {
        self.size = size;
        self.enabled = true;
        self.offset = IVec2::ZERO;
        self.advance = IVec2::ZERO;
        self.needs_clear = true;
        self.obstacles = [Vec4::ZERO; MAX_OBSTACLES];
        self.obstacle_count = 0;
        self.impulse_data = vec![0.0; size * size];
        self.impulse_dirty = true;
        self.prev = images.add(scalar_wave_image(size));
        self.older = images.add(scalar_wave_image(size));
        self.next = images.add(scalar_wave_image(size));
        self.boundary = images.add(scalar_wave_image(size));
        self.impulse = images.add(impulse_image(size));
    }

    pub fn rotate(&mut self) {
        let previous = self.prev.clone();
        self.prev = self.next.clone();
        self.next = self.older.clone();
        self.older = previous;
    }

    pub fn set_window(&mut self, target: Vec2) {
        if self.size == 0 {
            return;
        }
        let origin = target - Vec2::splat(self.domain * 0.5);
        let offset = (origin / self.texel()).floor().as_ivec2();
        self.advance = offset - self.offset;
        self.offset = offset;
        if self.needs_clear {
            self.advance = IVec2::splat(self.size as i32);
            self.needs_clear = false;
        }
    }

    pub fn clear_impulse(&mut self) {
        if !self.impulse_dirty {
            return;
        }
        self.impulse_data.iter_mut().for_each(|value| *value = 0.0);
        self.impulse_dirty = false;
    }

    pub fn impulse(&self) -> &[f32] {
        &self.impulse_data
    }

    pub fn impulse_is_live(&self) -> bool {
        self.impulse_dirty
    }

    pub fn splat(&mut self, world: Vec2, radius: f32, amount: f32) {
        if self.size == 0 || amount == 0.0 || radius <= 0.0 {
            return;
        }
        self.impulse_dirty = true;
        let texel = self.texel();
        let centre = (world / texel - Vec2::splat(0.5)).round().as_ivec2();
        let reach = (radius / texel).ceil() as i32;
        let size = self.size as i32;
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let distance = vec2(dx as f32, dy as f32).length() * texel;
                if distance > radius {
                    continue;
                }
                let falloff = 0.5 + 0.5 * (PI * distance / radius).cos();
                let cell = centre + IVec2::new(dx, dy);
                let x = cell.x.rem_euclid(size) as usize;
                let y = cell.y.rem_euclid(size) as usize;
                self.impulse_data[y * self.size + x] += amount * falloff;
            }
        }
    }

    pub fn random_in_window(&mut self) -> Vec2 {
        let u = next_unit(&mut self.rng);
        let v = next_unit(&mut self.rng);
        self.bounds_min() + vec2(u, v) * self.domain
    }

    pub fn sim_uniform(&self) -> SurfaceWaveSimUniform {
        SurfaceWaveSimUniform {
            alpha: self.params.alpha,
            beta: self.params.beta,
            damping: self.params.damping,
            size: self.size as u32,
            toroidal: 1,
            sponge: self.sponge,
            offset_x: self.offset.x,
            offset_y: self.offset.y,
            advance_x: self.advance.x,
            advance_y: self.advance.y,
            texel: self.texel(),
            water_height: self.water_height,
            sponge_damp: self.sponge_damp,
            obstacle_count: self.obstacle_count,
        }
    }

    pub fn material_uniform(&self) -> SurfaceWaveUniform {
        if self.size == 0 || !self.enabled {
            return SurfaceWaveUniform::default();
        }
        SurfaceWaveUniform {
            bounds_min: self.bounds_min(),
            texel: self.texel(),
            size: self.size as f32,
            gain: self.gain,
            fade: self.fade,
        }
    }
}

fn scalar_wave_image(size: usize) -> Image {
    let mut image = Image::new(
        Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0u8; size * size * 4],
        FORMAT,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage |=
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    image
}

fn impulse_image(size: usize) -> Image {
    Image::new(
        Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0u8; size * size * 4],
        FORMAT,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

fn prepare_surface_wave_grid(
    quality: Option<Res<WaterQualityConfig>>,
    mut grid: ResMut<SurfaceWaveGrid>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(quality) = quality else {
        return;
    };
    let size = quality.surface_wave_resolution;
    if size == 0 {
        grid.enabled = false;
        return;
    }
    if grid.size != size {
        grid.rebuild(size, &mut images);
    }
}

fn follow_surface_wave_window(
    sea: Res<SeaState>,
    surface: Option<Res<WaterSurface>>,
    materials: Option<Res<Assets<WaterMaterial>>>,
    boats: Query<(&Transform, &Boat)>,
    viewer: Res<SeaViewer>,
    mut grid: ResMut<SurfaceWaveGrid>,
) {
    if grid.size == 0 {
        return;
    }
    grid.water_height = sea.sea_level;
    if let (Some(surface), Some(materials)) = (surface.as_deref(), materials.as_deref()) {
        if let Some(material) = materials.get(&surface.material) {
            grid.terrain_field = material.extension.terrain_field;
            grid.terrain = material.extension.terrain_height.clone();
        }
    }
    let target = boats
        .iter()
        .next()
        .map(|(transform, _)| transform.translation.xz())
        .unwrap_or(viewer.position.xz());
    grid.rotate();
    grid.set_window(target);
}

pub fn bow_stamp_strength(speed: f32, dt: f32) -> f32 {
    speed * BOW_STAMP_PER_SPEED * dt
}

fn stamp_surface_waves(
    time: Res<Time>,
    forcing: Res<SurfaceForcing>,
    mut grid: ResMut<SurfaceWaveGrid>,
    mut images: ResMut<Assets<Image>>,
    boats: Query<(Entity, &Transform, Option<&Buoyant>, Option<&BuoyancyWaterSamples>)>,
    obstacles: Query<(&Transform, &WaveObstacle)>,
    mut hull_speed: Local<HullSpeedHistory>,
    mut splash_history: Local<ProbeTracks>,
) {
    if grid.size == 0 {
        return;
    }
    let dt = time.delta_secs().min(0.1);
    grid.clear_impulse();
    grid.obstacle_count = 0;
    for (transform, obstacle) in &obstacles {
        let slot = grid.obstacle_count as usize;
        if slot == MAX_OBSTACLES {
            break;
        }
        let at = transform.translation;
        grid.obstacles[slot] = Vec4::new(at.x, at.z, obstacle.radius, 0.0);
        grid.obstacle_count += 1;
    }
    if dt > 0.0 {
        for (entity, transform, buoyant, samples) in &boats {
            let at = transform.translation;
            let speed = hull_speed.track(entity, at.xz(), dt);
            let slot = grid.obstacle_count as usize;
            if slot < MAX_OBSTACLES {
                grid.obstacles[slot] = Vec4::new(at.x, at.z, HULL_BEAM * 0.6, 0.0);
                grid.obstacle_count += 1;
            }
            if speed > 0.05 {
                let strength = bow_stamp_strength(speed, dt);
                let forward = transform.rotation * Vec3::Z;
                let bow = at + forward * (HULL_LENGTH * 0.5);
                let stern = at - forward * (HULL_LENGTH * 0.5);
                grid.splat(bow.xz(), BOW_STAMP_RADIUS, strength);
                grid.splat(stern.xz(), BOW_STAMP_RADIUS, -strength * STERN_STAMP_SHARE);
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
                        SPLASH_RADIUS,
                        -splash.speed * SPLASH_STAMP_PER_SPEED * dt,
                    );
                }
            }
        }
    }
    let drops = (forcing.raindrop_rate() * dt).min(RAIN_DROPS_PER_FRAME as f32) as u32;
    for _ in 0..drops {
        let world = grid.random_in_window();
        grid.splat(world, RAIN_DROP_RADIUS, -RAIN_DROP_STRENGTH);
    }
    if grid.impulse_dirty {
        if let Some(mut image) = images.get_mut(&grid.impulse) {
            write_scalar_field(&mut image, &grid.impulse_data);
        }
    }
}

fn sync_surface_wave_material(
    surface: Option<Res<WaterSurface>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    grid: Res<SurfaceWaveGrid>,
) {
    let Some(surface) = surface else {
        return;
    };
    let field = grid.material_uniform();
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        if material.extension.surface_wave != grid.prev {
            material.extension.surface_wave = grid.prev.clone();
        }
        if material.extension.surface_wave_field != field {
            material.extension.surface_wave_field = field;
        }
    }
}

#[derive(Resource)]
struct SurfaceWaveShader(Handle<Shader>);

#[derive(Resource, Default, Clone)]
struct ExtractedSurfaceWave {
    ready: bool,
    shader: Option<Handle<Shader>>,
    sim: SurfaceWaveSimUniform,
    obstacles: SurfaceWaveObstacles,
    terrain_field: WorldField,
    prev: Handle<Image>,
    older: Handle<Image>,
    next: Handle<Image>,
    boundary: Handle<Image>,
    impulse: Handle<Image>,
    terrain: Handle<Image>,
}

fn extract_surface_wave(
    grid: Extract<Res<SurfaceWaveGrid>>,
    shader: Extract<Res<SurfaceWaveShader>>,
    mut extracted: ResMut<ExtractedSurfaceWave>,
) {
    extracted.ready = grid.enabled && grid.size > 0;
    extracted.shader = Some(shader.0.clone());
    extracted.sim = grid.sim_uniform();
    extracted.obstacles = SurfaceWaveObstacles {
        discs: grid.obstacles,
    };
    extracted.terrain_field = grid.terrain_field;
    extracted.prev = grid.prev.clone();
    extracted.older = grid.older.clone();
    extracted.next = grid.next.clone();
    extracted.boundary = grid.boundary.clone();
    extracted.impulse = grid.impulse.clone();
    extracted.terrain = grid.terrain.clone();
}

fn layout_clear() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SurfaceWaveSimUniform::min_size().get()),
            storage_2d_read_write(6, FORMAT),
            storage_2d_write(7, FORMAT),
        ],
    }
}

fn layout_boundary() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SurfaceWaveSimUniform::min_size().get()),
            sampled_2d_unfilterable(8),
            uniform(9, WorldField::min_size().get()),
            uniform(10, SurfaceWaveObstacles::min_size().get()),
            storage_2d_write(11, FORMAT),
        ],
    }
}

fn layout_stamp() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SurfaceWaveSimUniform::min_size().get()),
            sampled_2d_unfilterable(3),
            sampled_2d_unfilterable(5),
            storage_2d_read_write(6, FORMAT),
        ],
    }
}

fn layout_step() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SurfaceWaveSimUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            sampled_2d_unfilterable(3),
            storage_2d_write(4, FORMAT),
        ],
    }
}

#[derive(Default, Clone)]
pub(crate) struct StagedUniform {
    buffer: Option<Buffer>,
    bytes: Vec<u8>,
}

impl StagedUniform {
    pub(crate) fn sync<T>(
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

    pub(crate) fn resource(&self) -> Option<BindingResource<'_>> {
        Some(self.buffer.as_ref()?.as_entire_binding().into())
    }
}

#[derive(Default)]
struct BoundGrid {
    prev: Handle<Image>,
    older: Handle<Image>,
    next: Handle<Image>,
    boundary: Handle<Image>,
    impulse: Handle<Image>,
    terrain: Handle<Image>,
}

struct WaveViews<'a> {
    prev: &'a GpuImage,
    older: &'a GpuImage,
    next: &'a GpuImage,
    boundary: &'a GpuImage,
    impulse: &'a GpuImage,
    terrain: &'a GpuImage,
}

#[derive(Resource, Default)]
struct SurfaceWaveGpuState {
    pipelines: Option<[CachedComputePipelineId; 4]>,
    sim: StagedUniform,
    field: StagedUniform,
    obstacles: StagedUniform,
    bind_groups: Option<[BindGroup; 4]>,
    bound: Option<BoundGrid>,
    cleared_once: bool,
}

fn build_bind_groups(
    device: &RenderDevice,
    pipeline_cache: &PipelineCache,
    state: &SurfaceWaveGpuState,
    views: &WaveViews,
) -> [BindGroup; 4] {
    let sim = || state.sim.resource().expect("sim uniform staged");
    let field = || state.field.resource().expect("field uniform staged");
    let discs = || state.obstacles.resource().expect("obstacle uniform staged");
    let prev = || BindingResource::TextureView(&views.prev.texture_view);
    let older = || BindingResource::TextureView(&views.older.texture_view);
    let next = || BindingResource::TextureView(&views.next.texture_view);
    let boundary = || BindingResource::TextureView(&views.boundary.texture_view);
    let impulse = || BindingResource::TextureView(&views.impulse.texture_view);
    let terrain = || BindingResource::TextureView(&views.terrain.texture_view);

    let clear_layout = pipeline_cache.get_bind_group_layout(&layout_clear());
    let clear = bind_group(
        device,
        LABEL,
        &clear_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim() },
            BindGroupEntry { binding: 6, resource: prev() },
            BindGroupEntry { binding: 7, resource: older() },
        ],
    );
    let border_layout = pipeline_cache.get_bind_group_layout(&layout_boundary());
    let border = bind_group(
        device,
        LABEL,
        &border_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim() },
            BindGroupEntry { binding: 8, resource: terrain() },
            BindGroupEntry { binding: 9, resource: field() },
            BindGroupEntry { binding: 10, resource: discs() },
            BindGroupEntry { binding: 11, resource: boundary() },
        ],
    );
    let stamp_layout = pipeline_cache.get_bind_group_layout(&layout_stamp());
    let stamp = bind_group(
        device,
        LABEL,
        &stamp_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim() },
            BindGroupEntry { binding: 3, resource: boundary() },
            BindGroupEntry { binding: 5, resource: impulse() },
            BindGroupEntry { binding: 6, resource: prev() },
        ],
    );
    let step_layout = pipeline_cache.get_bind_group_layout(&layout_step());
    let step = bind_group(
        device,
        LABEL,
        &step_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim() },
            BindGroupEntry { binding: 1, resource: prev() },
            BindGroupEntry { binding: 2, resource: older() },
            BindGroupEntry { binding: 3, resource: boundary() },
            BindGroupEntry { binding: 4, resource: next() },
        ],
    );
    [clear, border, stamp, step]
}

fn run_surface_wave(
    mut state: ResMut<SurfaceWaveGpuState>,
    data: Res<ExtractedSurfaceWave>,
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
                layout_clear(),
                "surface_wave_clear",
            ),
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader.clone(),
                layout_boundary(),
                "surface_wave_boundary",
            ),
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader.clone(),
                layout_stamp(),
                "surface_wave_stamp",
            ),
            queue_compute(
                &pipeline_cache,
                LABEL,
                shader,
                layout_step(),
                "surface_wave_step",
            ),
        ]);
    }
    let Some(ids) = state.pipelines else {
        return;
    };
    let [Some(first), Some(second), Some(third), Some(fourth)] =
        ids.map(|id| pipeline_cache.get_compute_pipeline(id))
    else {
        return;
    };
    let pipelines = [first, second, third, fourth];
    let (Some(prev), Some(older), Some(next), Some(boundary), Some(impulse), Some(terrain)) = (
        images.get(&data.prev),
        images.get(&data.older),
        images.get(&data.next),
        images.get(&data.boundary),
        images.get(&data.impulse),
        images.get(&data.terrain),
    ) else {
        return;
    };
    let views = WaveViews {
        prev,
        older,
        next,
        boundary,
        impulse,
        terrain,
    };

    let mut sim = data.sim;
    if !state.cleared_once {
        sim.advance_x = sim.size as i32;
        sim.advance_y = sim.size as i32;
    }
    state.sim.sync(&device, &queue, "surface_wave_sim", &sim);
    state
        .field
        .sync(&device, &queue, "surface_wave_field", &data.terrain_field);
    state
        .obstacles
        .sync(&device, &queue, "surface_wave_obstacles", &data.obstacles);

    let rebound = state.bound.as_ref().is_none_or(|bound| {
        bound.prev != data.prev
            || bound.older != data.older
            || bound.next != data.next
            || bound.boundary != data.boundary
            || bound.impulse != data.impulse
            || bound.terrain != data.terrain
    });
    if rebound || state.bind_groups.is_none() {
        let groups = build_bind_groups(&device, &pipeline_cache, &state, &views);
        state.bind_groups = Some(groups);
        state.bound = Some(BoundGrid {
            prev: data.prev.clone(),
            older: data.older.clone(),
            next: data.next.clone(),
            boundary: data.boundary.clone(),
            impulse: data.impulse.clone(),
            terrain: data.terrain.clone(),
        });
    }
    let Some(bind_groups) = state.bind_groups.as_ref() else {
        return;
    };
    let side = groups_for(data.sim.size, WAVE_GRID_WORKGROUP);
    let groups = [side, side, 1];

    let mut frame = begin_encoder(&device, LABEL);
    {
        let mut pass = begin_pass(&mut frame, LABEL);
        dispatch_into(&mut pass, pipelines[0], &bind_groups[0], groups);
        dispatch_into(&mut pass, pipelines[1], &bind_groups[1], groups);
        dispatch_into(&mut pass, pipelines[2], &bind_groups[2], groups);
        dispatch_into(&mut pass, pipelines[3], &bind_groups[3], groups);
    }
    queue.submit([frame.finish()]);
    state.cleared_once = true;
}

pub struct SurfaceWaveGpuPlugin;

impl Plugin for SurfaceWaveGpuPlugin {
    fn build(&self, app: &mut App) {
        let shader = app
            .world()
            .resource::<AssetServer>()
            .load(SURFACE_WAVE_SHADER_PATH);
        app.insert_resource(SurfaceWaveShader(shader))
            .init_resource::<SurfaceWaveGrid>()
            .add_systems(
                Update,
                (
                    prepare_surface_wave_grid,
                    follow_surface_wave_window,
                    stamp_surface_waves,
                    sync_surface_wave_material,
                )
                    .chain(),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SurfaceWaveGpuState>()
            .init_resource::<ExtractedSurfaceWave>()
            .add_systems(ExtractSchedule, extract_surface_wave)
            .add_systems(
                Render,
                run_surface_wave.in_set(RenderSystems::PrepareResources),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bindings(layout: BindGroupLayoutDescriptor) -> Vec<u32> {
        layout.entries.iter().map(|entry| entry.binding).collect()
    }

    #[test]
    fn the_wave_uniform_matches_the_shader_layout() {
        assert_eq!(SurfaceWaveSimUniform::min_size().get(), 56);
        assert_eq!(SurfaceWaveObstacles::min_size().get(), 256);
        assert_eq!(SurfaceWaveUniform::min_size().get(), 24);
        let source = include_str!("../shaders/water/surface_wave.wesl");
        for field in [
            "alpha:",
            "beta:",
            "damping:",
            "size:",
            "toroidal:",
            "sponge:",
            "offset_x:",
            "offset_y:",
            "advance_x:",
            "advance_y:",
            "texel:",
            "water_height:",
            "sponge_damp:",
            "obstacle_count:",
        ] {
            assert!(
                source.contains(field),
                "surface_wave.wesl is missing the `{field}` field"
            );
        }
        let grid = include_str!("../shaders/water/wave_grid.wesl");
        for field in ["bounds_min:", "texel:", "size:", "gain:", "fade:"] {
            assert!(
                grid.contains(field),
                "wave_grid.wesl is missing the `{field}` field"
            );
        }
    }

    #[test]
    fn the_step_damps_the_sponge_before_the_wave_update() {
        let source = include_str!("../shaders/water/surface_wave.wesl");
        assert!(source.contains("sponge * sw_sim.damping * (held"));
        assert!(source.contains("smoothstep(0.0, max(sw_sim.sponge, 1.0), edge)"));
    }

    #[test]
    fn the_boundary_masks_terrain_and_hulls() {
        let source = include_str!("../shaders/water/surface_wave.wesl");
        assert!(source.contains("fn surface_wave_boundary"));
        assert!(source.contains(
            "field2d_sample_r(sw_terrain, sw_terrain_field, world) > sw_sim.water_height"
        ));
        assert!(source.contains("length(world - disc.xy) < disc.z"));
    }

    #[test]
    fn the_material_reads_the_grid_in_absolute_texture_cells() {
        let source = include_str!("../shaders/water/wave_grid.wesl");
        assert!(source.contains("world_xz / wave_grid.texel - vec2<f32>(0.5)"));
    }

    #[test]
    fn no_stage_binds_a_wave_texture_two_ways() {
        let stamp = bindings(layout_stamp());
        assert!(stamp.contains(&6));
        assert!(!stamp.contains(&1));
        let step = bindings(layout_step());
        assert!(step.contains(&1));
        assert!(!step.contains(&6));
        let clear = bindings(layout_clear());
        assert!(clear.contains(&6) && clear.contains(&7));
        assert!(!clear.contains(&1) && !clear.contains(&2));
        let border = bindings(layout_boundary());
        assert!(border.contains(&11));
        assert!(!border.contains(&3));
    }

    #[test]
    fn the_window_keeps_the_target_centred_and_the_advance_honest() {
        let mut images = Assets::<Image>::default();
        let mut grid = SurfaceWaveGrid::default();
        grid.rebuild(64, &mut images);
        grid.set_window(vec2(10.0, 10.0));
        let texel = grid.texel();
        let centre = grid.bounds_min() + Vec2::splat(grid.domain * 0.5);
        assert!(centre.distance(vec2(10.0, 10.0)) <= texel * 2.0);
        assert_eq!(grid.advance, IVec2::splat(64));
        grid.set_window(vec2(10.0 + texel * 3.0, 10.0));
        assert_eq!(grid.advance, IVec2::new(3, 0));
        assert!(grid.covers(vec2(10.0, 10.0)));
    }

    #[test]
    fn a_splat_lands_on_the_texture_cell_of_its_world_position() {
        let mut images = Assets::<Image>::default();
        let mut grid = SurfaceWaveGrid::default();
        grid.rebuild(16, &mut images);
        grid.offset = IVec2::new(40, -40);
        let world = vec2(1.0, -1.0);
        grid.splat(world, grid.texel() * 0.4, 1.0);
        let texel = grid.texel();
        let cell = (world / texel - Vec2::splat(0.5)).round().as_ivec2();
        let x = cell.x.rem_euclid(16) as usize;
        let y = cell.y.rem_euclid(16) as usize;
        assert!(grid.impulse_data[y * 16 + x] > 0.9);
    }

    #[test]
    fn rotation_cycles_the_three_wave_textures() {
        let mut images = Assets::<Image>::default();
        let mut grid = SurfaceWaveGrid::default();
        grid.rebuild(8, &mut images);
        let (first_prev, first_older, first_next) =
            (grid.prev.clone(), grid.older.clone(), grid.next.clone());
        grid.rotate();
        assert_eq!(grid.prev, first_next);
        assert_eq!(grid.older, first_prev);
        assert_eq!(grid.next, first_older);
        grid.rotate();
        grid.rotate();
        assert_eq!(grid.prev, first_prev);
    }

    #[test]
    fn a_bow_stamp_delivers_the_same_water_whatever_the_frame_rate() {
        let at_sixty = bow_stamp_strength(6.0, 1.0 / 60.0) * 60.0;
        let at_thirty = bow_stamp_strength(6.0, 1.0 / 30.0) * 30.0;
        assert!(
            (at_sixty - at_thirty).abs() < 1.0e-6,
            "a second of sailing injects the same water at any frame rate: {at_sixty} vs {at_thirty}"
        );
        assert!(
            at_sixty < 0.5,
            "a second beside a fast hull must not pile up a half metre of water: {at_sixty}"
        );
    }

    #[test]
    fn a_disabled_grid_never_lets_the_shaders_sample() {
        assert_eq!(
            SurfaceWaveGrid::default().material_uniform(),
            SurfaceWaveUniform::default()
        );
    }
}
