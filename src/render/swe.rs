use std::collections::HashMap;
use std::f32::consts::PI;

use bevy::{
    asset::RenderAssetUsages,
    core_pipeline::{Core3d, Core3dSystems},
    prelude::*,
    render::{
        Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
        extract_component::{ExtractComponent, ExtractComponentPlugin},
        render_asset::RenderAssets,
        render_resource::{
            BindGroup, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
            BindGroupLayoutEntry, BindingResource, BindingType, BlendState, Buffer,
            BufferBindingType, BufferDescriptor, BufferSize, BufferUsages,
            CachedComputePipelineId, CachedRenderPipelineId, ColorTargetState,
            ColorWrites, CompareFunction, DepthStencilState, Extent3d, FragmentState, IndexFormat,
            MultisampleState, PipelineCache, RenderPassDescriptor,
            RenderPipelineDescriptor, ShaderStages, ShaderType, StencilFaceState, StencilState,
            StoreOp, TextureDimension, TextureFormat, TextureUsages, VertexState,
            binding_types::uniform_buffer as view_uniform_buffer,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        texture::GpuImage,
        view::{ViewDepthStencilTexture, ViewTarget, ViewUniform, ViewUniformOffset, ViewUniforms},
    },
    shader::Shader,
};

use bevy_shader_kit::{PostProcessPassSet, WorldField};
use bevy_shader_kit::compute::{
    begin_encoder, begin_pass, bind_group, dispatch_into, encode_uniform, groups_for,
    queue_compute, sampled_2d_unfilterable, storage, storage_2d_write, storage_read, uniform,
    uniform_buffer,
};

use crate::ocean::forcing::SurfaceForcing;
use crate::ocean::quality::WaterQualityConfig;
use crate::simulation::swe::{FoamParams, SWEParticleParams, SWEParams, SWE_VELOCITY_DAMPING};
use crate::simulation::write_scalar_field;
use crate::{WaterMaterial, WaterSurface};

pub const SWE_BOUNDARIES_SHADER: &str =
    "embedded://world_water/shaders/water/swe_boundaries.wesl";
pub const SWE_HEIGHT_SHADER: &str = "embedded://world_water/shaders/water/swe_height.wesl";
pub const SWE_VELOCITY_SHADER: &str = "embedded://world_water/shaders/water/swe_velocity.wesl";
pub const SWE_PARTICLES_SHADER: &str = "embedded://world_water/shaders/water/swe_particles.wesl";
pub const SWE_FOAM_SHADER: &str = "embedded://world_water/shaders/water/foam_sim.wesl";
pub const SWE_SPRAY_SHADER: &str = "embedded://world_water/shaders/water/swe_spray.wesl";

pub const SWE_WORKGROUP: u32 = 8;
pub const SWE_PARTICLE_WORKGROUP: u32 = 64;
pub const SWE_MAX_PARTICLES: usize = 65536;
pub const SWE_MAX_SUBSTEPS: u32 = 4;
pub const SWE_ARG_SLOTS: u64 = 16;
pub const SWE_ARG_DISPATCH: u64 = 8;
pub const SWE_ARG_DRAW: u64 = 20;
pub const SWE_ARG_LIVE_DISPATCH: u64 = 40;
pub const SWE_ARG_KEPT_DISPATCH: u64 = 52;
pub const SWE_SPRAY_CORNERS: u32 = 4;
pub const SWE_SPRAY_INDICES: u32 = 6;

const DEPTH_FORMAT: TextureFormat = TextureFormat::R32Float;
const VELOCITY_FORMAT: TextureFormat = TextureFormat::Rg32Float;
const LABEL: &str = "swe";
const MAX_STEP: f32 = 0.1;
const PLACEHOLDER: u32 = 2;
const SWE_LUX_PER_UNIT: f32 = 1.0 / 10000.0;
const SWE_SPRAY_MIN_LIGHT: f32 = 0.35;
const SWE_SPRAY_VERTICES: [u16; 6] = [0, 1, 2, 2, 1, 3];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SweSimUniform {
    pub gravity: f32,
    pub texel: f32,
    pub time_step: f32,
    pub damping: f32,
    pub wind_x: f32,
    pub wind_y: f32,
    pub width: u32,
    pub height: u32,
    pub substeps: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SweParticleUniform {
    pub gravity: f32,
    pub drag: f32,
    pub particle_volume: f32,
    pub step_height: f32,
    pub texel: f32,
    pub time_step: f32,
    pub origin: Vec2,
    pub width: u32,
    pub height: u32,
    pub max_particles: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SweFoamUniform {
    pub texel: f32,
    pub time_step: f32,
    pub trap_min: f32,
    pub trap_max: f32,
    pub trap_scale: f32,
    pub steep_min: f32,
    pub steep_max: f32,
    pub steep_scale: f32,
    pub diffusion: f32,
    pub dissipation: f32,
    pub width: u32,
    pub height: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct SweFieldUniform {
    pub bounds_min: Vec2,
    pub texel: f32,
    pub width: f32,
    pub height: f32,
    pub gain: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SweSprayUniform {
    pub size: f32,
    pub opacity: f32,
    pub speed_scale: f32,
    pub pad0: f32,
    pub sun: Vec4,
    pub fade: Vec2,
    pub pad1: f32,
    pub pad2: f32,
}

#[derive(Component, Clone, Copy, Default, ExtractComponent)]
#[extract_app(RenderApp)]
pub struct SweSprayView;

#[derive(Component, Clone, Copy, Debug, Reflect)]
pub struct SweSpring {
    pub at: Vec2,
    pub radius: f32,
    pub depth_per_second: f32,
}

#[derive(Resource)]
pub struct SweField {
    pub enabled: bool,
    pub resolution: UVec2,
    pub origin: Vec2,
    pub texel: f32,
    pub substeps: u32,
    pub params: SWEParams,
    pub particle_params: SWEParticleParams,
    pub foam_params: FoamParams,
    pub wind: Vec2,
    pub max_particles: usize,
    pub gain: f32,
    pub spray_size: f32,
    pub spray_opacity: f32,
    pub spray_speed_scale: f32,
    pub spray_fade: Vec2,
    pub spray_light: Vec4,
    pub terrain: Handle<Image>,
    pub depth: [Handle<Image>; 2],
    pub velocity: [Handle<Image>; 2],
    pub foam: [Handle<Image>; 2],
    pub published_depth: Handle<Image>,
    pub published_foam: Handle<Image>,
    pub rain: Handle<Image>,
    terrain_data: Vec<f32>,
    rain_data: Vec<f32>,
    revision: u64,
    seeded: bool,
    terrain_dirty: bool,
    rain_dirty: bool,
}

impl Default for SweField {
    fn default() -> Self {
        Self {
            enabled: false,
            resolution: UVec2::ZERO,
            origin: Vec2::ZERO,
            texel: 1.0,
            substeps: 2,
            params: SWEParams::default(),
            particle_params: SWEParticleParams::default(),
            foam_params: FoamParams::default(),
            wind: Vec2::ZERO,
            max_particles: SWE_MAX_PARTICLES,
            gain: 1.0,
            spray_size: 0.5,
            spray_opacity: 0.55,
            spray_speed_scale: 6.0,
            spray_fade: vec2(160.0, 320.0),
            spray_light: Vec4::new(0.4, 0.8, 0.45, 1.6),
            terrain: default(),
            depth: [default(), default()],
            velocity: [default(), default()],
            foam: [default(), default()],
            published_depth: default(),
            published_foam: default(),
            rain: default(),
            terrain_data: Vec::new(),
            rain_data: Vec::new(),
            revision: 0,
            seeded: false,
            terrain_dirty: false,
            rain_dirty: false,
        }
    }
}

impl SweField {
    pub fn cells(&self) -> usize {
        self.resolution.x as usize * self.resolution.y as usize
    }

    pub fn is_live(&self) -> bool {
        self.enabled && self.resolution.x > 1 && self.resolution.y > 1 && self.texel > 0.0
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn is_seeded(&self) -> bool {
        self.seeded
    }

    pub fn cell_of(&self, world: Vec2) -> UVec2 {
        let at = ((world - self.origin) / self.texel).floor().as_ivec2();
        UVec2::new(
            at.x.clamp(0, self.resolution.x as i32 - 1) as u32,
            at.y.clamp(0, self.resolution.y as i32 - 1) as u32,
        )
    }

    pub fn cell_center(&self, cell: UVec2) -> Vec2 {
        self.origin + (cell.as_vec2() + Vec2::splat(0.5)) * self.texel
    }

    pub fn ensure_textures(&mut self, images: &mut Assets<Image>) {
        if self.resolution.x > 0 {
            return;
        }
        self.rebuild(UVec2::splat(PLACEHOLDER), Vec2::ZERO, 1.0, images);
        self.enabled = false;
    }

    pub fn rebuild(
        &mut self,
        resolution: UVec2,
        origin: Vec2,
        texel: f32,
        images: &mut Assets<Image>,
    ) {
        self.resolution = resolution;
        self.origin = origin;
        self.texel = texel;
        self.enabled = true;
        self.seeded = false;
        self.revision += 1;
        let cells = self.cells();
        self.terrain_data = vec![0.0; cells];
        self.rain_data = vec![0.0; cells];
        self.terrain_dirty = true;
        self.rain_dirty = true;
        self.params.texel = texel;
        self.terrain = images.add(field_image(resolution, DEPTH_FORMAT));
        self.rain = images.add(field_image(resolution, DEPTH_FORMAT));
        self.depth = [
            images.add(field_image(resolution, DEPTH_FORMAT)),
            images.add(field_image(resolution, DEPTH_FORMAT)),
        ];
        self.velocity = [
            images.add(field_image(resolution, VELOCITY_FORMAT)),
            images.add(field_image(resolution, VELOCITY_FORMAT)),
        ];
        self.foam = [
            images.add(field_image(resolution, DEPTH_FORMAT)),
            images.add(field_image(resolution, DEPTH_FORMAT)),
        ];
        self.published_depth = images.add(plain_image(resolution, DEPTH_FORMAT));
        self.published_foam = images.add(plain_image(resolution, DEPTH_FORMAT));
    }

    pub fn seed(&mut self, terrain: Vec<f32>) {
        if terrain.len() != self.cells() {
            return;
        }
        self.terrain_data = terrain;
        self.seeded = true;
        self.terrain_dirty = true;
        self.revision += 1;
    }

    pub fn terrain_at(&self, world: Vec2) -> f32 {
        self.terrain_data[self.index(self.cell_of(world))]
    }

    pub fn rain_at(&self, world: Vec2) -> f32 {
        self.rain_data[self.index(self.cell_of(world))]
    }

    fn index(&self, cell: UVec2) -> usize {
        cell.y as usize * self.resolution.x as usize + cell.x as usize
    }

    pub fn begin_frame(&mut self) {
        if !self.rain_dirty {
            return;
        }
        self.rain_data.iter_mut().for_each(|value| *value = 0.0);
        self.rain_dirty = true;
    }

    pub fn rain_everywhere(&mut self, depth: f32) {
        if depth == 0.0 || !self.is_live() {
            return;
        }
        for value in self.rain_data.iter_mut() {
            *value += depth;
        }
        self.rain_dirty = true;
    }

    pub fn pour(&mut self, world: Vec2, radius: f32, depth: f32) {
        if !self.is_live() || depth == 0.0 || radius <= 0.0 {
            return;
        }
        let reach = (radius / self.texel).ceil() as i32;
        let centre = self.cell_of(world).as_ivec2();
        for dy in -reach..=reach {
            for dx in -reach..=reach {
                let at = centre + IVec2::new(dx, dy);
                if at.x < 0
                    || at.y < 0
                    || at.x >= self.resolution.x as i32
                    || at.y >= self.resolution.y as i32
                {
                    continue;
                }
                let offset = vec2(dx as f32, dy as f32) * self.texel;
                let distance = offset.length();
                if distance > radius {
                    continue;
                }
                let falloff = 0.5 + 0.5 * (PI * distance / radius).cos();
                let cell = self.index(at.as_uvec2());
                self.rain_data[cell] += depth * falloff;
                self.rain_dirty = true;
            }
        }
    }

    pub fn field_uniform(&self) -> SweFieldUniform {
        if !self.is_live() {
            return SweFieldUniform::default();
        }
        SweFieldUniform {
            bounds_min: self.origin,
            texel: self.texel,
            width: self.resolution.x as f32,
            height: self.resolution.y as f32,
            gain: self.gain,
        }
    }

    pub fn spray_uniform(&self) -> SweSprayUniform {
        if !self.is_live() {
            return SweSprayUniform::default();
        }
        SweSprayUniform {
            size: self.spray_size,
            opacity: self.spray_opacity,
            speed_scale: self.spray_speed_scale,
            sun: self.spray_light,
            fade: self.spray_fade,
            ..default()
        }
    }

    pub fn sim_uniform(&self, step: f32) -> SweSimUniform {
        SweSimUniform {
            gravity: self.params.gravity,
            texel: self.texel,
            time_step: step,
            damping: SWE_VELOCITY_DAMPING,
            wind_x: self.wind.x,
            wind_y: self.wind.y,
            width: self.resolution.x,
            height: self.resolution.y,
            substeps: self.substeps,
            pad0: 0,
        }
    }

    pub fn particle_uniform(&self, step: f32) -> SweParticleUniform {
        SweParticleUniform {
            gravity: self.particle_params.gravity,
            drag: self.particle_params.drag,
            particle_volume: self.particle_params.volume,
            step_height: self.particle_params.step_height,
            texel: self.texel,
            time_step: step,
            origin: self.origin,
            width: self.resolution.x,
            height: self.resolution.y,
            max_particles: self.max_particles as u32,
            pad0: 0,
        }
    }

    pub fn foam_uniform(&self, step: f32) -> SweFoamUniform {
        let foam = self.foam_params;
        SweFoamUniform {
            texel: self.texel,
            time_step: step,
            trap_min: foam.trap_min,
            trap_max: foam.trap_max,
            trap_scale: foam.trap_scale,
            steep_min: foam.steep_min,
            steep_max: foam.steep_max,
            steep_scale: foam.steep_scale,
            diffusion: foam.diffusion,
            dissipation: foam.dissipation,
            width: self.resolution.x,
            height: self.resolution.y,
            pad0: 0,
            pad1: 0,
        }
    }

    fn upload(&mut self, images: &mut Assets<Image>) {
        if self.terrain_dirty {
            if let Some(mut image) = images.get_mut(&self.terrain) {
                write_scalar_field(&mut image, &self.terrain_data);
            }
            self.terrain_dirty = false;
        }
        if self.rain_dirty {
            if let Some(mut image) = images.get_mut(&self.rain) {
                write_scalar_field(&mut image, &self.rain_data);
            }
            self.rain_dirty = false;
        }
    }
}

fn field_image(resolution: UVec2, format: TextureFormat) -> Image {
    let mut image = plain_image(resolution, format);
    image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
    image
}

fn plain_image(resolution: UVec2, format: TextureFormat) -> Image {
    Image::new_uninit(
        Extent3d {
            width: resolution.x,
            height: resolution.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        format,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

fn prepare_swe_grid(
    quality: Option<Res<WaterQualityConfig>>,
    surface: Option<Res<WaterSurface>>,
    materials: Res<Assets<WaterMaterial>>,
    mut field: ResMut<SweField>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(quality) = quality else {
        return;
    };
    let Some(surface) = surface else {
        return;
    };
    let Some(handle) = surface.all().next() else {
        return;
    };
    let Some(material) = materials.get(handle) else {
        return;
    };
    let terrain_field = material.extension.terrain_field;
    if terrain_field.inv_size.x <= 0.0 || terrain_field.inv_size.y <= 0.0 {
        return;
    }
    let resolution = UVec2::splat(quality.swe_resolution.max(2) as u32);
    let size = Vec2::splat(1.0) / terrain_field.inv_size;
    let texel = (size / resolution.as_vec2()).max(Vec2::splat(0.01)).x;
    if !field.is_live()
        || field.resolution != resolution
        || field.origin != terrain_field.bounds_min
        || (field.texel - texel).abs() > 1.0e-4
    {
        field.rebuild(resolution, terrain_field.bounds_min, texel, &mut images);
        field.substeps = quality.swe_substeps.clamp(1, SWE_MAX_SUBSTEPS);
    }
    if field.is_seeded() {
        return;
    }
    let Some(terrain_image) = images.get(&material.extension.terrain_height) else {
        return;
    };
    let mut terrain = Vec::with_capacity(field.cells());
    for j in 0..field.resolution.y {
        for i in 0..field.resolution.x {
            let at = field.cell_center(UVec2::new(i, j));
            terrain.push(sample_r(terrain_image, terrain_field, at));
        }
    }
    field.seed(terrain);
}

fn sample_r(image: &Image, field: WorldField, world: Vec2) -> f32 {
    let Some(bytes) = image.data.as_deref() else {
        return 0.0;
    };
    let width = image.width().max(1) as i32;
    let height = image.height().max(1) as i32;
    let uv = (world - field.bounds_min) * field.inv_size;
    let pos = (uv * vec2(width as f32, height as f32) - Vec2::splat(0.5))
        .clamp(Vec2::ZERO, vec2(width as f32 - 1.0, height as f32 - 1.0));
    let channel =
        (image.texture_descriptor.format.block_copy_size(None).unwrap_or(4) as usize / 4).max(1);
    let read = |x: i32, y: i32| -> f32 {
        let offset = (y as usize * width as usize + x as usize) * channel * 4;
        let end = offset + 4;
        if end > bytes.len() {
            return 0.0;
        }
        f32::from_le_bytes(bytes[offset..end].try_into().unwrap())
    };
    let x0 = pos.x.floor() as i32;
    let y0 = pos.y.floor() as i32;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = pos.x - x0 as f32;
    let fy = pos.y - y0 as f32;
    let near = read(x0, y0).lerp(read(x1, y0), fx);
    near.lerp(read(x0, y1).lerp(read(x1, y1), fx), fy)
}

fn step_swe_inputs(
    time: Res<Time>,
    forcing: Res<SurfaceForcing>,
    springs: Query<&SweSpring>,
    mut field: ResMut<SweField>,
    mut images: ResMut<Assets<Image>>,
) {
    if !field.is_live() {
        return;
    }
    let dt = time.delta_secs().min(MAX_STEP);
    let steps = field.substeps.clamp(1, SWE_MAX_SUBSTEPS);
    let step = (dt / steps as f32).min(MAX_STEP);
    field.params.time_step = step;
    field.begin_frame();
    field.rain_everywhere(forcing.raindrop_rate() * step);
    for spring in &springs {
        field.pour(spring.at, spring.radius, spring.depth_per_second * step);
    }
    field.upload(&mut images);
}

fn sync_swe_material(
    surface: Option<Res<WaterSurface>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    field: Res<SweField>,
) {
    let Some(surface) = surface else {
        return;
    };
    let uniform = field.field_uniform();
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        if material.extension.swe_field != uniform {
            material.extension.swe_field = uniform;
        }
        if material.extension.swe_depth != field.published_depth {
            material.extension.swe_depth = field.published_depth.clone();
        }
        if material.extension.swe_foam != field.published_foam {
            material.extension.swe_foam = field.published_foam.clone();
        }
    }
}

fn sync_swe_sun(
    lights: Query<(&DirectionalLight, &GlobalTransform)>,
    mut field: ResMut<SweField>,
) {
    let Some((light, transform)) = lights.iter().next() else {
        return;
    };
    let direction = -*transform.forward();
    let brightness = (light.illuminance * SWE_LUX_PER_UNIT).max(SWE_SPRAY_MIN_LIGHT);
    let sun = Vec4::new(direction.x, direction.y, direction.z, brightness);
    if field.spray_light != sun {
        field.spray_light = sun;
    }
}

#[derive(Resource, Clone)]
struct SweShaders {
    boundaries: Handle<Shader>,
    height: Handle<Shader>,
    velocity: Handle<Shader>,
    particles: Handle<Shader>,
    foam: Handle<Shader>,
    spray: Handle<Shader>,
}

#[derive(Resource, Default, Clone)]
struct ExtractedSwe {
    shaders: Option<SweShaders>,
    ready: bool,
    resolution: UVec2,
    max_particles: usize,
    substeps: u32,
    step: f32,
    layout_revision: u64,
    sim: SweSimUniform,
    particles: SweParticleUniform,
    foam: SweFoamUniform,
    spray: SweSprayUniform,
    terrain: Handle<Image>,
    depth: [Handle<Image>; 2],
    velocity: [Handle<Image>; 2],
    foam_field: [Handle<Image>; 2],
    rain: Handle<Image>,
    published_depth: Handle<Image>,
    published_foam: Handle<Image>,
}

fn extract_swe(
    field: Extract<Res<SweField>>,
    shaders: Extract<Res<SweShaders>>,
    mut extracted: ResMut<ExtractedSwe>,
) {
    extracted.ready = field.is_live() && field.is_seeded();
    extracted.resolution = field.resolution;
    extracted.max_particles = field.max_particles;
    extracted.substeps = field.substeps.clamp(1, SWE_MAX_SUBSTEPS);
    extracted.step = field.params.time_step;
    extracted.layout_revision = field.revision();
    extracted.sim = field.sim_uniform(extracted.step);
    extracted.particles = field.particle_uniform(extracted.step);
    extracted.foam = field.foam_uniform(extracted.step * extracted.substeps as f32);
    extracted.spray = field.spray_uniform();
    extracted.terrain = field.terrain.clone();
    extracted.depth = field.depth.clone();
    extracted.velocity = field.velocity.clone();
    extracted.foam_field = field.foam.clone();
    extracted.rain = field.rain.clone();
    extracted.published_depth = field.published_depth.clone();
    extracted.published_foam = field.published_foam.clone();
    extracted.shaders = Some(shaders.clone());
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

fn layout_boundaries() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SweSimUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            storage(3, 4),
            storage(5, 4),
            storage(6, 4),
        ],
    }
}

fn layout_grid() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SweSimUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            storage_read(3, 4),
            sampled_2d_unfilterable(4),
            storage_read(5, 4),
            storage_read(6, 4),
            storage_2d_write(7, DEPTH_FORMAT),
            storage(8, 4),
        ],
    }
}

fn layout_velocity() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SweSimUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            sampled_2d_unfilterable(3),
            storage_read(4, 4),
            storage_2d_write(5, VELOCITY_FORMAT),
        ],
    }
}

fn layout_particles() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SweParticleUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            sampled_2d_unfilterable(3),
            storage_read(4, 4),
            storage(5, 4),
            storage(6, 4),
            storage(7, 4),
            storage(8, 4),
            storage(9, 16),
            storage(10, 16),
            storage(11, 16),
            storage(12, 16),
            storage(13, 4),
            storage(14, 4),
            storage(15, 4),
            storage_2d_write(16, DEPTH_FORMAT),
            storage_2d_write(17, VELOCITY_FORMAT),
        ],
    }
}

fn layout_foam() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            uniform(0, SweFoamUniform::min_size().get()),
            sampled_2d_unfilterable(1),
            sampled_2d_unfilterable(2),
            sampled_2d_unfilterable(3),
            sampled_2d_unfilterable(4),
            storage_2d_write(5, DEPTH_FORMAT),
        ],
    }
}

fn layout_spray_view() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        LABEL,
        &BindGroupLayoutEntries::single(ShaderStages::VERTEX, view_uniform_buffer::<ViewUniform>(true)),
    )
}

fn vertex_uniform(binding: u32, size: u64, stages: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: BufferSize::new(size),
        },
        count: None,
    }
}

fn vertex_storage_read(binding: u32, size: u64, stages: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: stages,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: BufferSize::new(size),
        },
        count: None,
    }
}

fn layout_spray() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: LABEL.into(),
        entries: vec![
            vertex_uniform(
                0,
                SweSprayUniform::min_size().get(),
                ShaderStages::VERTEX_FRAGMENT,
            ),
            vertex_storage_read(1, 16, ShaderStages::VERTEX),
            vertex_storage_read(2, 16, ShaderStages::VERTEX),
        ],
    }
}

#[derive(Clone, Copy)]
struct SwePipelines {
    boundaries: CachedComputePipelineId,
    flux_limit: CachedComputePipelineId,
    height: CachedComputePipelineId,
    advect: CachedComputePipelineId,
    create: CachedComputePipelineId,
    advance: CachedComputePipelineId,
    apply: CachedComputePipelineId,
    compact: CachedComputePipelineId,
    resolve: CachedComputePipelineId,
    fold: CachedComputePipelineId,
    indirect: CachedComputePipelineId,
    dispatch: CachedComputePipelineId,
    compacted: CachedComputePipelineId,
    foam_generate: CachedComputePipelineId,
    foam_diffuse: CachedComputePipelineId,
    foam_advect: CachedComputePipelineId,
}

#[derive(Default)]
struct SweBuffers {
    layout_revision: u64,
    walls: Option<Buffer>,
    wf_x: Option<Buffer>,
    wf_y: Option<Buffer>,
    debt: Option<Buffer>,
    flux_scale: Option<Buffer>,
    pool_u: Option<Buffer>,
    pool_v: Option<Buffer>,
    pool_h: Option<Buffer>,
    args: Option<Buffer>,
    dispatch_args: Option<Buffer>,
    pos: Option<Buffer>,
    vel: Option<Buffer>,
    pos_next: Option<Buffer>,
    vel_next: Option<Buffer>,
}

#[derive(Default)]
struct SweBindGroups {
    boundaries: Option<BindGroup>,
    create: Option<BindGroup>,
    grid: Option<BindGroup>,
    advect: Option<BindGroup>,
    apply: Option<BindGroup>,
    foam_in: Option<BindGroup>,
    foam_out: Option<BindGroup>,
}

#[derive(Resource, Default)]
struct SweGpuState {
    pipelines: Option<SwePipelines>,
    buffers: SweBuffers,
    sim: StagedUniform,
    particles: StagedUniform,
    foam: StagedUniform,
    spray: StagedUniform,
    spray_group: Option<BindGroup>,
    spray_pipelines: HashMap<(TextureFormat, u32, TextureFormat), CachedRenderPipelineId>,
    depth_parity: usize,
    foam_parity: usize,
    groups: HashMap<(usize, usize), SweBindGroups>,
}

#[derive(Resource)]
struct SweSprayGeometry {
    indices: Buffer,
}

fn spray_index_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(SWE_SPRAY_VERTICES.len() * 2);
    for index in SWE_SPRAY_VERTICES {
        bytes.extend_from_slice(&index.to_ne_bytes());
    }
    bytes
}

fn init_swe_spray_geometry(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let bytes = spray_index_bytes();
    let indices = device.create_buffer(&BufferDescriptor {
        label: Some("swe_spray_indices"),
        size: bytes.len() as u64,
        usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&indices, 0, &bytes);
    commands.insert_resource(SweSprayGeometry { indices });
}

fn spray_pipeline_descriptor(
    shader: &Handle<Shader>,
    target: TextureFormat,
    samples: u32,
    depth: TextureFormat,
) -> RenderPipelineDescriptor {
    RenderPipelineDescriptor {
        label: Some("swe spray".into()),
        layout: vec![layout_spray_view(), layout_spray()],
        vertex: VertexState {
            shader: shader.clone(),
            ..default()
        },
        depth_stencil: Some(DepthStencilState {
            format: depth,
            depth_write_enabled: Some(false),
            depth_compare: Some(CompareFunction::GreaterEqual),
            stencil: StencilState {
                front: StencilFaceState::IGNORE,
                back: StencilFaceState::IGNORE,
                read_mask: 0,
                write_mask: 0,
            },
            bias: Default::default(),
        }),
        multisample: MultisampleState {
            count: samples,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(FragmentState {
            shader: shader.clone(),
            targets: vec![Some(ColorTargetState {
                format: target,
                blend: Some(BlendState::ALPHA_BLENDING),
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    }
}

fn empty_buffer(
    device: &RenderDevice,
    label: &'static str,
    size: u64,
    extra: BufferUsages,
) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn ensure_buffers(device: &RenderDevice, state: &mut SweGpuState, data: &ExtractedSwe) {
    if state.buffers.layout_revision == data.layout_revision && state.buffers.walls.is_some() {
        return;
    }
    let cells = data.resolution.x as u64 * data.resolution.y as u64;
    let particles = data.max_particles as u64;
    state.buffers = SweBuffers {
        layout_revision: data.layout_revision,
        walls: Some(empty_buffer(device, "swe_walls", cells * 4, BufferUsages::empty())),
        wf_x: Some(empty_buffer(device, "swe_wf_x", cells * 4, BufferUsages::empty())),
        wf_y: Some(empty_buffer(device, "swe_wf_y", cells * 4, BufferUsages::empty())),
        debt: Some(empty_buffer(
            device,
            "swe_debt",
            cells * 2 * 4,
            BufferUsages::empty(),
        )),
        flux_scale: Some(empty_buffer(
            device,
            "swe_flux_scale",
            cells * 4,
            BufferUsages::empty(),
        )),
        pool_u: Some(empty_buffer(device, "swe_pool_u", cells * 4, BufferUsages::empty())),
        pool_v: Some(empty_buffer(device, "swe_pool_v", cells * 4, BufferUsages::empty())),
        pool_h: Some(empty_buffer(device, "swe_pool_h", cells * 4, BufferUsages::empty())),
        args: Some(empty_buffer(
            device,
            "swe_args",
            SWE_ARG_SLOTS * 4,
            BufferUsages::COPY_SRC,
        )),
        dispatch_args: Some(device.create_buffer(&BufferDescriptor {
            label: Some("swe_dispatch_args"),
            size: SWE_ARG_SLOTS * 4,
            usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })),
        pos: Some(empty_buffer(
            device,
            "swe_pos",
            particles * 16,
            BufferUsages::empty(),
        )),
        vel: Some(empty_buffer(
            device,
            "swe_vel",
            particles * 16,
            BufferUsages::empty(),
        )),
        pos_next: Some(empty_buffer(
            device,
            "swe_pos_next",
            particles * 16,
            BufferUsages::empty(),
        )),
        vel_next: Some(empty_buffer(
            device,
            "swe_vel_next",
            particles * 16,
            BufferUsages::empty(),
        )),
    };
    state.groups.clear();
    state.spray_group = None;
}

struct SweViews<'a> {
    terrain: &'a GpuImage,
    rain: &'a GpuImage,
    depth: [&'a GpuImage; 2],
    velocity: [&'a GpuImage; 2],
    foam: [&'a GpuImage; 2],
}

fn view(texture: &GpuImage) -> BindingResource<'_> {
    BindingResource::TextureView(&texture.texture_view)
}

fn buffer(resource: &Option<Buffer>) -> BindingResource<'_> {
    resource
        .as_ref()
        .expect("swe buffers allocated")
        .as_entire_binding()
        .into()
}

fn particle_entries<'a>(
    particle: BindingResource<'a>,
    views: &'a SweViews<'a>,
    buffers: &'a SweBuffers,
    flow_in: &'a GpuImage,
    flow_out: &'a GpuImage,
    read: usize,
    write: usize,
) -> Vec<BindGroupEntry<'a>> {
    vec![
        BindGroupEntry { binding: 0, resource: particle },
        BindGroupEntry { binding: 1, resource: view(views.depth[read]) },
        BindGroupEntry { binding: 2, resource: view(views.terrain) },
        BindGroupEntry { binding: 3, resource: view(flow_in) },
        BindGroupEntry { binding: 4, resource: buffer(&buffers.walls) },
        BindGroupEntry { binding: 5, resource: buffer(&buffers.wf_x) },
        BindGroupEntry { binding: 6, resource: buffer(&buffers.wf_y) },
        BindGroupEntry { binding: 7, resource: buffer(&buffers.debt) },
        BindGroupEntry { binding: 8, resource: buffer(&buffers.args) },
        BindGroupEntry { binding: 9, resource: buffer(&buffers.pos) },
        BindGroupEntry { binding: 10, resource: buffer(&buffers.vel) },
        BindGroupEntry { binding: 11, resource: buffer(&buffers.pos_next) },
        BindGroupEntry { binding: 12, resource: buffer(&buffers.vel_next) },
        BindGroupEntry { binding: 13, resource: buffer(&buffers.pool_u) },
        BindGroupEntry { binding: 14, resource: buffer(&buffers.pool_v) },
        BindGroupEntry { binding: 15, resource: buffer(&buffers.pool_h) },
        BindGroupEntry { binding: 16, resource: view(views.depth[write]) },
        BindGroupEntry { binding: 17, resource: view(flow_out) },
    ]
}

fn foam_entries<'a>(
    foam: BindingResource<'a>,
    views: &'a SweViews<'a>,
    flow: &'a GpuImage,
    source: &'a GpuImage,
    target: &'a GpuImage,
    write: usize,
) -> Vec<BindGroupEntry<'a>> {
    vec![
        BindGroupEntry { binding: 0, resource: foam },
        BindGroupEntry { binding: 1, resource: view(views.depth[write]) },
        BindGroupEntry { binding: 2, resource: view(views.terrain) },
        BindGroupEntry { binding: 3, resource: view(flow) },
        BindGroupEntry { binding: 4, resource: view(source) },
        BindGroupEntry { binding: 5, resource: view(target) },
    ]
}

fn build_bind_groups(
    device: &RenderDevice,
    cache: &PipelineCache,
    state: &SweGpuState,
    views: &SweViews,
    buffers: &SweBuffers,
    depth_parity: usize,
    foam_parity: usize,
) -> SweBindGroups {
    let read = depth_parity;
    let write = 1 - depth_parity;
    let sim = state.sim.resource().expect("swe sim uniform");
    let particle = state.particles.resource().expect("swe particle uniform");
    let foam = state.foam.resource().expect("swe foam uniform");
    let flow = views.velocity[0];
    let advected = views.velocity[1];

    let boundaries_layout = cache.get_bind_group_layout(&layout_boundaries());
    let boundaries = bind_group(
        device,
        LABEL,
        &boundaries_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim.clone() },
            BindGroupEntry { binding: 1, resource: view(views.depth[read]) },
            BindGroupEntry { binding: 2, resource: view(views.terrain) },
            BindGroupEntry { binding: 3, resource: buffer(&buffers.walls) },
            BindGroupEntry { binding: 5, resource: buffer(&buffers.wf_x) },
            BindGroupEntry { binding: 6, resource: buffer(&buffers.wf_y) },
        ],
    );

    let grid_layout = cache.get_bind_group_layout(&layout_grid());
    let grid = bind_group(
        device,
        LABEL,
        &grid_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim.clone() },
            BindGroupEntry { binding: 1, resource: view(views.depth[write]) },
            BindGroupEntry { binding: 2, resource: view(flow) },
            BindGroupEntry { binding: 3, resource: buffer(&buffers.walls) },
            BindGroupEntry { binding: 4, resource: view(views.rain) },
            BindGroupEntry { binding: 5, resource: buffer(&buffers.wf_x) },
            BindGroupEntry { binding: 6, resource: buffer(&buffers.wf_y) },
            BindGroupEntry { binding: 7, resource: view(views.depth[read]) },
            BindGroupEntry { binding: 8, resource: buffer(&buffers.flux_scale) },
        ],
    );

    let velocity_layout = cache.get_bind_group_layout(&layout_velocity());
    let advect = bind_group(
        device,
        LABEL,
        &velocity_layout,
        &[
            BindGroupEntry { binding: 0, resource: sim },
            BindGroupEntry { binding: 1, resource: view(flow) },
            BindGroupEntry { binding: 2, resource: view(views.depth[read]) },
            BindGroupEntry { binding: 3, resource: view(views.terrain) },
            BindGroupEntry { binding: 4, resource: buffer(&buffers.walls) },
            BindGroupEntry { binding: 5, resource: view(advected) },
        ],
    );

    let particles_layout = cache.get_bind_group_layout(&layout_particles());
    let create = bind_group(
        device,
        LABEL,
        &particles_layout,
        &particle_entries(
            particle.clone(),
            views,
            buffers,
            flow,
            advected,
            read,
            write,
        ),
    );
    let apply = bind_group(
        device,
        LABEL,
        &particles_layout,
        &particle_entries(particle, views, buffers, advected, flow, read, write),
    );

    let foam_layout = cache.get_bind_group_layout(&layout_foam());
    let foam_in = bind_group(
        device,
        LABEL,
        &foam_layout,
        &foam_entries(
            foam.clone(),
            views,
            flow,
            views.foam[foam_parity],
            views.foam[1 - foam_parity],
            write,
        ),
    );
    let foam_out = bind_group(
        device,
        LABEL,
        &foam_layout,
        &foam_entries(
            foam,
            views,
            flow,
            views.foam[1 - foam_parity],
            views.foam[foam_parity],
            write,
        ),
    );

    SweBindGroups {
        boundaries: Some(boundaries),
        create: Some(create),
        grid: Some(grid),
        advect: Some(advect),
        apply: Some(apply),
        foam_in: Some(foam_in),
        foam_out: Some(foam_out),
    }
}

fn run_swe(
    mut state: ResMut<SweGpuState>,
    data: Res<ExtractedSwe>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if !data.ready {
        return;
    }
    let Some(shaders) = data.shaders.as_ref() else {
        return;
    };
    if state.pipelines.is_none() {
        state.pipelines = Some(SwePipelines {
            boundaries: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.boundaries.clone(),
                layout_boundaries(),
                "swe_boundaries",
            ),
            flux_limit: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.height.clone(),
                layout_grid(),
                "swe_flux_limit",
            ),
            height: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.height.clone(),
                layout_grid(),
                "swe_height",
            ),
            advect: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.velocity.clone(),
                layout_velocity(),
                "swe_advect",
            ),
            create: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_create",
            ),
            advance: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_advance",
            ),
            apply: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_apply",
            ),
            compact: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_compact",
            ),
            resolve: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_resolve",
            ),
            fold: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_fold",
            ),
            indirect: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_indirect",
            ),
            dispatch: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_dispatch",
            ),
            compacted: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.particles.clone(),
                layout_particles(),
                "swe_particles_compacted",
            ),
            foam_generate: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.foam.clone(),
                layout_foam(),
                "foam_generate",
            ),
            foam_diffuse: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.foam.clone(),
                layout_foam(),
                "foam_diffuse",
            ),
            foam_advect: queue_compute(
                &pipeline_cache,
                LABEL,
                shaders.foam.clone(),
                layout_foam(),
                "foam_advect",
            ),
        });
    }
    let Some(pipelines) = state.pipelines.clone() else {
        return;
    };
    let (
        Some(boundaries),
        Some(flux_limit),
        Some(height),
        Some(advect),
        Some(create),
        Some(advance),
        Some(apply),
        Some(compact),
        Some(resolve),
        Some(fold),
        Some(indirect),
        Some(dispatch_particles),
        Some(compacted),
        Some(foam_generate),
        Some(foam_diffuse),
        Some(foam_advect),
    ) = (
        pipeline_cache.get_compute_pipeline(pipelines.boundaries),
        pipeline_cache.get_compute_pipeline(pipelines.flux_limit),
        pipeline_cache.get_compute_pipeline(pipelines.height),
        pipeline_cache.get_compute_pipeline(pipelines.advect),
        pipeline_cache.get_compute_pipeline(pipelines.create),
        pipeline_cache.get_compute_pipeline(pipelines.advance),
        pipeline_cache.get_compute_pipeline(pipelines.apply),
        pipeline_cache.get_compute_pipeline(pipelines.compact),
        pipeline_cache.get_compute_pipeline(pipelines.resolve),
        pipeline_cache.get_compute_pipeline(pipelines.fold),
        pipeline_cache.get_compute_pipeline(pipelines.indirect),
        pipeline_cache.get_compute_pipeline(pipelines.dispatch),
        pipeline_cache.get_compute_pipeline(pipelines.compacted),
        pipeline_cache.get_compute_pipeline(pipelines.foam_generate),
        pipeline_cache.get_compute_pipeline(pipelines.foam_diffuse),
        pipeline_cache.get_compute_pipeline(pipelines.foam_advect),
    ) else {
        return;
    };

    let (
        Some(terrain),
        Some(rain),
        Some(depth_a),
        Some(depth_b),
        Some(flow_a),
        Some(flow_b),
        Some(foam_a),
        Some(foam_b),
        Some(published_depth),
        Some(published_foam),
    ) = (
        images.get(&data.terrain),
        images.get(&data.rain),
        images.get(&data.depth[0]),
        images.get(&data.depth[1]),
        images.get(&data.velocity[0]),
        images.get(&data.velocity[1]),
        images.get(&data.foam_field[0]),
        images.get(&data.foam_field[1]),
        images.get(&data.published_depth),
        images.get(&data.published_foam),
    ) else {
        return;
    };

    ensure_buffers(&device, &mut state, &data);
    state.sim.sync(&device, &queue, "swe_sim", &data.sim);
    state
        .particles
        .sync(&device, &queue, "swe_particles", &data.particles);
    state.foam.sync(&device, &queue, "swe_foam", &data.foam);

    let depth_parity = state.depth_parity;
    let foam_parity = state.foam_parity;
    let views = SweViews {
        terrain,
        rain,
        depth: [depth_a, depth_b],
        velocity: [flow_a, flow_b],
        foam: [foam_a, foam_b],
    };
    let key = (depth_parity, foam_parity);
    if !state.groups.contains_key(&key) {
        let fresh = build_bind_groups(
            &device,
            &pipeline_cache,
            &state,
            &views,
            &state.buffers,
            depth_parity,
            foam_parity,
        );
        state.groups.insert(key, fresh);
    }
    let Some(groups) = state.groups.get(&key) else {
        return;
    };
    let (
        Some(boundaries_group),
        Some(create_group),
        Some(grid_group),
        Some(advect_group),
        Some(apply_group),
        Some(foam_in),
        Some(foam_out),
    ) = (
        groups.boundaries.as_ref(),
        groups.create.as_ref(),
        groups.grid.as_ref(),
        groups.advect.as_ref(),
        groups.apply.as_ref(),
        groups.foam_in.as_ref(),
        groups.foam_out.as_ref(),
    ) else {
        return;
    };

    let grid = [
        groups_for(data.resolution.x, SWE_WORKGROUP),
        groups_for(data.resolution.y, SWE_WORKGROUP),
        1,
    ];
    let one = [1, 1, 1];
    let (Some(particle_args), Some(arg_slots)) =
        (state.buffers.args.clone(), state.buffers.dispatch_args.clone())
    else {
        return;
    };

    let mut frame = begin_encoder(&device, LABEL);
    for _ in 0..data.substeps {
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, boundaries, boundaries_group, grid);
        }
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, create, create_group, grid);
            dispatch_into(&mut pass, dispatch_particles, apply_group, one);
        }
        frame.copy_buffer_to_buffer(&particle_args, 0, &arg_slots, 0, SWE_ARG_SLOTS * 4);
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, flux_limit, grid_group, grid);
        }
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, height, grid_group, grid);
        }
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, advect, advect_group, grid);
            pass.set_pipeline(advance);
            pass.set_bind_group(0, apply_group, &[]);
            pass.dispatch_workgroups_indirect(&arg_slots, SWE_ARG_LIVE_DISPATCH);
        }
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, apply, apply_group, grid);
            pass.set_pipeline(compact);
            pass.set_bind_group(0, apply_group, &[]);
            pass.dispatch_workgroups_indirect(&arg_slots, SWE_ARG_LIVE_DISPATCH);
            dispatch_into(&mut pass, compacted, apply_group, one);
        }
        frame.copy_buffer_to_buffer(&particle_args, 0, &arg_slots, 0, SWE_ARG_SLOTS * 4);
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            pass.set_pipeline(resolve);
            pass.set_bind_group(0, apply_group, &[]);
            pass.dispatch_workgroups_indirect(&arg_slots, SWE_ARG_KEPT_DISPATCH);
            dispatch_into(&mut pass, fold, apply_group, one);
        }
        {
            let mut pass = begin_pass(&mut frame, LABEL);
            dispatch_into(&mut pass, indirect, apply_group, one);
        }
    }
    frame.copy_buffer_to_buffer(&particle_args, 0, &arg_slots, 0, SWE_ARG_SLOTS * 4);
    {
        let mut pass = begin_pass(&mut frame, LABEL);
        dispatch_into(&mut pass, foam_generate, foam_in, grid);
    }
    {
        let mut pass = begin_pass(&mut frame, LABEL);
        dispatch_into(&mut pass, foam_diffuse, foam_out, grid);
    }
    {
        let mut pass = begin_pass(&mut frame, LABEL);
        dispatch_into(&mut pass, foam_advect, foam_in, grid);
    }
    let size = Extent3d {
        width: data.resolution.x,
        height: data.resolution.y,
        depth_or_array_layers: 1,
    };
    frame.copy_texture_to_texture(
        views.depth[1 - depth_parity].texture.as_image_copy(),
        published_depth.texture.as_image_copy(),
        size,
    );
    frame.copy_texture_to_texture(
        views.foam[1 - foam_parity].texture.as_image_copy(),
        published_foam.texture.as_image_copy(),
        size,
    );
    queue.submit([frame.finish()]);

    state.depth_parity = 1 - depth_parity;
    state.foam_parity = 1 - foam_parity;
}

fn draw_swe_spray(
    view: ViewQuery<(
        &ViewTarget,
        &ViewUniformOffset,
        &Msaa,
        &SweSprayView,
        Option<&ViewDepthStencilTexture>,
    )>,
    data: Res<ExtractedSwe>,
    mut state: ResMut<SweGpuState>,
    geometry: Res<SweSprayGeometry>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut ctx: RenderContext,
) {
    if !data.ready || data.max_particles == 0 {
        return;
    }
    let (Some(args), Some(pos), Some(vel)) = (
        state.buffers.dispatch_args.as_ref(),
        state.buffers.pos.as_ref(),
        state.buffers.vel.as_ref(),
    ) else {
        return;
    };
    let (args, pos, vel) = (args.clone(), pos.clone(), vel.clone());
    let (view_target, offset, msaa, _view, view_depth) = view.into_inner();
    let Some(depth) = view_depth else {
        return;
    };
    state.spray.sync(&device, &queue, "swe_spray", &data.spray);
    let Some(spray_binding) = state.spray.resource() else {
        return;
    };
    let fresh = if state.spray_group.is_none() {
        Some(device.create_bind_group(
            Some("swe spray"),
            &pipeline_cache.get_bind_group_layout(&layout_spray()),
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: spray_binding,
                },
                BindGroupEntry {
                    binding: 1,
                    resource: pos.as_entire_binding().into(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: vel.as_entire_binding().into(),
                },
            ],
        ))
    } else {
        None
    };
    if let Some(group) = fresh {
        state.spray_group = Some(group);
    }
    let target = view_target.main_texture_format();
    let samples = msaa.samples();
    let depth_format = depth.texture().format();
    let id = match state.spray_pipelines.get(&(target, samples, depth_format)) {
        Some(id) => *id,
        None => {
            let Some(spray) = data.shaders.as_ref().map(|shaders| shaders.spray.clone()) else {
                return;
            };
            let id = pipeline_cache
                .queue_render_pipeline(spray_pipeline_descriptor(&spray, target, samples, depth_format));
            state.spray_pipelines.insert((target, samples, depth_format), id);
            id
        }
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(id) else {
        return;
    };
    let Some(spray_group) = state.spray_group.as_ref() else {
        return;
    };
    let Some(view_binding) = view_uniforms.uniforms.binding() else {
        return;
    };
    let view_group = device.create_bind_group(
        Some("swe spray view"),
        &pipeline_cache.get_bind_group_layout(&layout_spray_view()),
        &[BindGroupEntry {
            binding: 0,
            resource: view_binding,
        }],
    );

    let mut pass = ctx.command_encoder().begin_render_pass(&RenderPassDescriptor {
        label: Some("swe spray"),
        color_attachments: &[Some(view_target.get_color_attachment())],
        depth_stencil_attachment: Some(depth.get_attachment(StoreOp::Store)),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &view_group, &[offset.offset]);
    pass.set_bind_group(1, spray_group, &[]);
    pass.set_index_buffer((&*geometry.indices).slice(..), IndexFormat::Uint16);
    pass.draw_indexed_indirect(&args, SWE_ARG_DRAW);
}

pub struct SweGpuPlugin;

impl Plugin for SweGpuPlugin {
    fn build(&self, app: &mut App) {
        let server = app.world().resource::<AssetServer>();
        let shaders = SweShaders {
            boundaries: server.load(SWE_BOUNDARIES_SHADER),
            height: server.load(SWE_HEIGHT_SHADER),
            velocity: server.load(SWE_VELOCITY_SHADER),
            particles: server.load(SWE_PARTICLES_SHADER),
            foam: server.load(SWE_FOAM_SHADER),
            spray: server.load(SWE_SPRAY_SHADER),
        };
        app.insert_resource(shaders)
            .init_resource::<SweField>()
            .add_plugins(ExtractComponentPlugin::<SweSprayView>::default())
            .add_systems(
                Update,
                (
                    prepare_swe_grid,
                    step_swe_inputs,
                    sync_swe_sun,
                    sync_swe_material,
                )
                    .chain(),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<SweGpuState>()
            .init_resource::<ExtractedSwe>()
            .add_systems(RenderStartup, init_swe_spray_geometry)
            .add_systems(ExtractSchedule, extract_swe)
            .add_systems(Render, run_swe.in_set(RenderSystems::PrepareResources))
            .add_systems(
                Core3d,
                draw_swe_spray
                    .in_set(Core3dSystems::EarlyPostProcess)
                    .before(PostProcessPassSet),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::scalar_field_matches;

    fn bindings(layout: BindGroupLayoutDescriptor) -> Vec<u32> {
        layout.entries.iter().map(|entry| entry.binding).collect()
    }

    #[test]
    fn the_swe_uniforms_match_the_shader_layouts() {
        assert_eq!(SweSimUniform::min_size().get(), 40);
        assert_eq!(SweParticleUniform::min_size().get(), 48);
        assert_eq!(SweFoamUniform::min_size().get(), 56);
        assert_eq!(SweFieldUniform::min_size().get(), 24);
        for (name, source, fields) in [
            (
                "swe_boundaries.wesl",
                include_str!("../shaders/water/swe_boundaries.wesl"),
                vec!["gravity:", "texel:", "time_step:", "width:", "height:"],
            ),
            (
                "swe_particles.wesl",
                include_str!("../shaders/water/swe_particles.wesl"),
                vec![
                    "drag:",
                    "particle_volume:",
                    "step_height:",
                    "origin:",
                    "max_particles:",
                ],
            ),
            (
                "foam_sim.wesl",
                include_str!("../shaders/water/foam_sim.wesl"),
                vec!["trap_min:", "steep_scale:", "diffusion:", "dissipation:"],
            ),
        ] {
            for field in fields {
                assert!(
                    source.contains(field),
                    "{name} is missing the `{field}` field"
                );
            }
        }
    }

    #[test]
    fn the_spray_uniform_matches_the_billboard_shader() {
        assert_eq!(SweSprayUniform::min_size().get(), 48);
        let source = include_str!("../shaders/water/swe_spray.wesl");
        for field in [
            "size: f32",
            "opacity: f32",
            "speed_scale: f32",
            "sun: vec4<f32>",
            "fade: vec2<f32>",
            "swe_pos: array<vec4<f32>>",
            "swe_vel: array<vec4<f32>>",
        ] {
            assert!(
                source.contains(field),
                "swe_spray.wesl is missing `{field}`"
            );
        }
    }

    #[test]
    fn the_spray_layout_is_visible_to_the_billboard_stages() {
        let layout = layout_spray();
        let uniform = layout
            .entries
            .iter()
            .find(|entry| entry.binding == 0)
            .unwrap();
        assert!(
            uniform.visibility.contains(ShaderStages::VERTEX),
            "the vertex stage sizes the puffs from the uniform"
        );
        assert!(
            uniform.visibility.contains(ShaderStages::FRAGMENT),
            "the fragment stage shades the puffs from the uniform"
        );
        for binding in [1, 2] {
            let entry = layout
                .entries
                .iter()
                .find(|entry| entry.binding == binding)
                .unwrap();
            assert_eq!(entry.visibility, ShaderStages::VERTEX);
        }
    }

    #[test]
    fn the_spray_draw_is_written_where_the_pass_reads_it() {
        assert_eq!(SWE_ARG_DRAW, 5 * 4);
        let source = include_str!("../shaders/water/swe_particles.wesl");
        assert!(source.contains("const SWE_ARG_DRAW: u32 = 5u;"));
        assert!(source.contains("const SWE_SPRAY_INDICES: u32 = 6u;"));
        for word in ["", " + 1u", " + 2u", " + 3u", " + 4u"] {
            assert!(
                source.contains(&format!("atomicStore(&swe_args[SWE_ARG_DRAW{word}],")),
                "the indexed draw needs all five argument words"
            );
        }
    }

    #[test]
    fn the_spray_geometry_is_one_indexed_quad() {
        assert_eq!(SWE_SPRAY_VERTICES.len() as u32, SWE_SPRAY_INDICES);
        assert!(
            SWE_SPRAY_VERTICES
                .iter()
                .all(|index| (*index as u32) < SWE_SPRAY_CORNERS)
        );
        assert_eq!(
            spray_index_bytes().len(),
            SWE_SPRAY_INDICES as usize * 2,
            "the index buffer is u16"
        );
    }

    #[test]
    fn the_spray_pass_blends_over_the_scene_without_writing_depth() {
        let descriptor = spray_pipeline_descriptor(
            &Handle::default(),
            TextureFormat::Bgra8UnormSrgb,
            4,
            TextureFormat::Depth32Float,
        );
        assert_eq!(descriptor.layout.len(), 2);
        assert_eq!(descriptor.multisample.count, 4);
        let depth = descriptor.depth_stencil.unwrap();
        assert_eq!(depth.format, TextureFormat::Depth32Float);
        assert_eq!(depth.depth_write_enabled, Some(false));
        assert_eq!(depth.depth_compare, Some(CompareFunction::GreaterEqual));
        let fragment = descriptor.fragment.unwrap();
        assert_eq!(fragment.targets[0].as_ref().unwrap().blend, Some(BlendState::ALPHA_BLENDING));
    }

    #[test]
    fn a_live_field_publishes_the_spray_look() {
        let mut images = Assets::<Image>::default();
        let mut field = SweField::default();
        field.rebuild(UVec2::splat(4), Vec2::ZERO, 1.0, &mut images);
        let uniform = field.spray_uniform();
        assert_eq!(uniform.size, field.spray_size);
        assert!(uniform.opacity > 0.0);
        assert!(uniform.speed_scale > 0.0);
        assert!(uniform.fade.y > uniform.fade.x);
        assert_eq!(uniform.sun.w, 1.6);
        assert_eq!(
            SweField::default().spray_uniform(),
            SweSprayUniform::default(),
            "a dry grid must not spray"
        );
    }

    #[test]
    fn no_stage_binds_a_field_two_ways() {
        let grid = bindings(layout_grid());
        assert!(grid.contains(&1) && grid.contains(&7));
        let particles = bindings(layout_particles());
        assert!(particles.contains(&1) && particles.contains(&16));
        assert!(particles.contains(&3) && particles.contains(&17));
        let velocity = bindings(layout_velocity());
        assert!(velocity.contains(&1) && velocity.contains(&5));
        let foam = bindings(layout_foam());
        assert!(foam.contains(&4) && foam.contains(&5));
    }

    #[test]
    fn the_field_reads_the_grid_in_absolute_texels() {
        let source = include_str!("../shaders/water/swe_grid.wesl");
        assert!(
            source.contains("(world_xz - swe_field.bounds_min) / swe_field.texel - vec2<f32>(0.5)")
        );
        let flood = include_str!("../shaders/water/flood.wesl");
        assert!(
            flood.contains("+ swe_depth_at(world_xz)"),
            "live SWE water must read as flood everywhere flood is sampled"
        );
        let water = include_str!("../shaders/water/water.wesl");
        assert!(water.contains("ctx.edge = max(ctx.edge, swe_foam_at(ctx.p.xz));"));
    }

    #[test]
    fn the_grid_seeds_from_the_terrain_and_starts_dry() {
        let mut images = Assets::<Image>::default();
        let mut field = SweField::default();
        field.rebuild(UVec2::splat(4), vec2(-2.0, -2.0), 1.0, &mut images);
        assert!(field.is_live());
        assert_eq!(field.cells(), 16);
        field.seed(vec![3.0; 16]);
        assert!(field.is_seeded());
        assert_eq!(field.terrain_at(vec2(0.0, 0.0)), 3.0);
        field.upload(&mut images);
        assert!(scalar_field_matches(
            images.get(&field.terrain).unwrap(),
            &[3.0; 16]
        ));
        field.upload(&mut images);
        assert!(scalar_field_matches(
            images.get(&field.terrain).unwrap(),
            &[3.0; 16]
        ));
    }

    #[test]
    fn a_spring_wets_only_the_cells_it_covers() {
        let mut images = Assets::<Image>::default();
        let mut field = SweField::default();
        field.rebuild(UVec2::splat(16), Vec2::ZERO, 1.0, &mut images);
        field.begin_frame();
        field.pour(vec2(8.5, 8.5), 2.0, 0.25);
        let wet = field.rain_data.iter().filter(|value| **value > 0.0).count();
        assert!(wet > 0, "a spring must wet the grid");
        assert!(wet < field.cells(), "a spring must not wet the whole grid");
        assert!(field.rain_at(vec2(8.5, 8.5)) > 0.0);
        assert_eq!(field.rain_at(vec2(0.5, 0.5)), 0.0);
        field.begin_frame();
        assert!(field.rain_data.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn a_pour_delivers_the_same_water_whatever_the_step() {
        let mut images = Assets::<Image>::default();
        let mut halves = SweField::default();
        halves.rebuild(UVec2::splat(16), Vec2::ZERO, 0.5, &mut images);
        for _ in 0..2 {
            halves.pour(vec2(8.0, 8.0), 1.5, 0.05);
        }
        let split = halves.rain_data.iter().sum::<f32>();
        let mut whole = SweField::default();
        whole.rebuild(UVec2::splat(16), Vec2::ZERO, 0.5, &mut images);
        whole.pour(vec2(8.0, 8.0), 1.5, 0.1);
        let single = whole.rain_data.iter().sum::<f32>();
        assert!(
            (split - single).abs() < 1.0e-5,
            "{split} vs {single}"
        );
    }

    #[test]
    fn the_substep_keeps_the_step_inside_the_stability_bound() {
        let mut images = Assets::<Image>::default();
        let mut field = SweField::default();
        field.rebuild(UVec2::splat(4), Vec2::ZERO, 1.0, &mut images);
        field.substeps = 4;
        let uniform = field.sim_uniform(MAX_STEP / 4.0);
        assert_eq!(uniform.substeps, 4);
        assert!(uniform.time_step <= MAX_STEP);
        assert_eq!(uniform.damping, SWE_VELOCITY_DAMPING);
    }

    #[test]
    fn a_dead_field_never_lets_the_shaders_sample() {
        assert_eq!(
            SweField::default().field_uniform(),
            SweFieldUniform::default()
        );
        assert!(!SweField::default().is_live());
    }

    #[test]
    fn placeholder_textures_exist_before_the_grid_is_live() {
        let mut images = Assets::<Image>::default();
        let mut field = SweField::default();
        field.ensure_textures(&mut images);
        assert!(!field.is_live(), "a placeholder grid must stay dark");
        assert!(images.contains(&field.published_depth));
        assert!(images.contains(&field.published_foam));
        assert_eq!(field.field_uniform(), SweFieldUniform::default());
        field.ensure_textures(&mut images);
        assert_eq!(field.resolution, UVec2::splat(PLACEHOLDER));
    }
}
