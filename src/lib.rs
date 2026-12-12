use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::NotShadowCaster,
    mesh::{Indices, PrimitiveTopology},
    pbr::StandardMaterial,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use bevy_shader_kit::{
    COAST_SLOPE_FLOOR, COAST_WOBBLE, FftBakeReceiver, FftSwellField, FftWaterTextures,
    SdfVolume, SwellSet, SwellWave, WaterCaustics, WaterCoast, WaterDetail, WaterDye,
    WaterMaterial, WaterMaterialExt, WaterOptics, WaterParams, WetSandMaterial,
    fft_derivatives_image, fft_displacement_image, fft_placeholder_image, lerp,
    shore_vert_damp, spawn_fft_bake,
};

pub mod bake;
pub mod boat;
pub mod bodies;
#[cfg(feature = "demo")]
pub mod demo;
pub mod flow_edit;
pub mod flood;
pub mod physics;
pub mod quality;
pub mod weather;

pub use bodies::{
    BodyOverrideChannels, LocalReflectionSphere, MAX_WATER_BODY_MATERIALS, OceanExclusionZone,
    WaterBodies, WaterBody, WaterBodyId, WaterBodyKind, WaterBodyMaterial, WaveSpectrumWeights,
};
pub use flow_edit::{FlowBrush, FlowEdit, FlowEditLayer, FlowGrid, FlowSpline};
pub use flood::{FLOOD_DRY_DEPTH, FloodField, FloodParams, SweFloodField};
pub use physics::{
    FloatingHull, HullEmission, WaterQuery, WaterSample, beer_lambert, light_shaft_intensity,
    step_hull, submerged_at,
};
pub use quality::{PassBudget, WaterQuality, WaterQualityConfig, vram_bytes};
pub use weather::{WeatherState, gerstner_steepness_sum, gerstner_wave};

pub trait SeaBed {
    fn ground_height(&self, x: f32, z: f32) -> f32;
    fn spill_height(&self, x: f32, z: f32) -> f32;
    fn texel(&self) -> Vec2;
}

#[derive(Component)]
pub struct Sea;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeaRing(pub u32);

#[derive(Component)]
struct SeaRingHole {
    variants: [Handle<Mesh>; HOLE_VARIANTS],
    offset: IVec2,
}

#[derive(Resource, Default)]
pub struct SeaViewer {
    pub position: Vec3,
}

#[derive(Resource)]
pub struct WaterSurface {
    pub material: Handle<WaterMaterial>,
}

#[derive(Resource)]
pub struct WetSandSurface {
    pub material: Handle<WetSandMaterial>,
}

#[derive(Resource)]
pub struct SeaState {
    pub base_level: f32,
    pub tide_amplitude: f32,
    pub tide_period: f32,
    pub wave_energy: f32,
    pub sea_level: f32,
    pub level_rate: f32,
    pub wetness_height: f32,
    pub swell_gain: f32,
    pub chop_gain: f32,
    pub storm_surge: f32,
    pub storm_surge_rate: f32,
    pub swells: SwellSet,
    pub optics: WaterOptics,
    pub detail: WaterDetail,
    pub dye: WaterDye,
    pub caustics: WaterCaustics,
    pub refraction: f32,
    pub tides_enabled: bool,
    pub swells_enabled: bool,
    pub wetness_enabled: bool,
    pub fft_enabled: bool,
    pub swell_strength: f32,
    pub chop_strength: f32,
    pub fft_swell: Option<FftSwellField>,
    pub fft_chop: Option<FftSwellField>,
    pub coast_enabled: bool,
    pub swash_amplitude: f32,
    pub feather_depth: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyeBand {
    Shallow,
    Deep,
}

impl DyeBand {
    pub fn name(self) -> &'static str {
        match self {
            DyeBand::Shallow => "shallow",
            DyeBand::Deep => "deep",
        }
    }
}

const MODERATE_SWELL: f32 = 0.50;
const MODERATE_CHOP: f32 = 0.70;
const STORM_SWELL: f32 = 1.60;
const STORM_CHOP: f32 = 1.40;

pub fn weather_strengths(energy: f32) -> (f32, f32) {
    let energy = energy.clamp(0.0, 1.0);
    if energy <= 0.5 {
        let t = energy / 0.5;
        (lerp(0.10, MODERATE_SWELL, t), lerp(0.25, MODERATE_CHOP, t))
    } else {
        let t = (energy - 0.5) / 0.5;
        (lerp(MODERATE_SWELL, STORM_SWELL, t), lerp(MODERATE_CHOP, STORM_CHOP, t))
    }
}

pub fn weather_gains(severity: f32) -> (f32, f32) {
    let (swell, chop) = weather_strengths(severity);
    (swell / MODERATE_SWELL, chop / MODERATE_CHOP)
}

impl Default for SeaState {
    fn default() -> Self {
        Self {
            base_level: -0.1,
            tide_amplitude: 0.6,
            tide_period: 240.0,
            wave_energy: 0.35,
            sea_level: -0.1,
            level_rate: 0.0,
            wetness_height: f32::MIN,
            swell_gain: 1.0,
            chop_gain: 1.0,
            storm_surge: 0.0,
            storm_surge_rate: 0.0,
            swells: SWELLS,
            optics: WaterOptics::default(),
            detail: WaterDetail::default(),
            dye: WaterDye::default(),
            caustics: WaterCaustics::default(),
            refraction: 0.35,
            tides_enabled: true,
            swells_enabled: true,
            wetness_enabled: true,
            fft_enabled: true,
            swell_strength: MODERATE_SWELL,
            chop_strength: MODERATE_CHOP,
            fft_swell: None,
            fft_chop: None,
            coast_enabled: true,
            swash_amplitude: 0.15,
            feather_depth: 0.6,
        }
    }
}

impl SeaState {
    pub fn effective_swells(&self) -> SwellSet {
        if self.swells_enabled {
            self.swells
        } else {
            SwellSet::default()
        }
    }

    pub fn effective_fft_strengths(&self) -> (f32, f32) {
        if self.fft_enabled && self.swells_enabled {
            (
                self.swell_strength * self.swell_gain,
                self.chop_strength * self.chop_gain,
            )
        } else {
            (0.0, 0.0)
        }
    }

    pub fn effective_wave_energy(&self) -> f32 {
        (self.wave_energy * self.swell_gain).clamp(0.0, 1.0)
    }

    pub fn fft_wave_height_at(&self, x: f32, z: f32, time: f32) -> Option<f32> {
        if !self.fft_enabled || !self.swells_enabled {
            return None;
        }
        let swell = self.fft_swell.as_ref()?;
        let (swell_gain, chop_gain) = self.effective_fft_strengths();
        let mut height = swell.height_at(x, z, time) * swell_gain;
        if let Some(chop) = self.fft_chop.as_ref() {
            height += chop.height_at(x, z, time) * chop_gain;
        }
        Some(height)
    }

    pub fn fft_wave_slope_at(&self, x: f32, z: f32, time: f32) -> Option<Vec2> {
        let step = 0.25;
        let here = self.fft_wave_height_at(x, z, time)?;
        let east = self.fft_wave_height_at(x + step, z, time)?;
        let north = self.fft_wave_height_at(x, z + step, time)?;
        Some(Vec2::new((east - here) / step, (north - here) / step))
    }

    pub fn effective_swash_amplitude(&self) -> f32 {
        self.swash_amplitude * (0.5 + self.effective_wave_energy())
    }

    pub fn coast_uniform(&self) -> WaterCoast {
        WaterCoast {
            swash_amplitude: self.effective_swash_amplitude(),
            swash_speed: COAST_SWASH_SPEED,
            swash_wavelength: COAST_SWASH_WAVELENGTH,
            swash_reach: self.max_crest_height(),
            feather_depth: self.feather_depth,
            foam_bands: COAST_FOAM_BANDS,
            lap_scale: COAST_LAP_SCALE,
            pad0: 0.0,
        }
    }

    pub fn shore_surface_height_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> f32 {
        self.surface_height_at(bed, x, z, time, true)
    }

    pub fn puddle_surface_height_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> f32 {
        self.surface_height_at(bed, x, z, time, false)
    }

    fn surface_height_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
        open_water: bool,
    ) -> f32 {
        let coastal = open_water && self.coast_enabled;
        let rest_depth = self.sea_level - bed.ground_height(x, z);
        let coast = self.coast_uniform();
        let swell = match self.fft_wave_height_at(x, z, time) {
            Some(height) => height,
            None => self.effective_swells().height_at(x, z, time, 0.0),
        };
        let swell = if coastal {
            swell * coast.vert_damp(rest_depth)
        } else {
            swell * shore_vert_damp(rest_depth)
        };
        let swash = if coastal && self.swells_enabled {
            let phase = coast_phase_at(bed, self.sea_level, &coast, x, z, time);
            coast.swash_at(rest_depth, phase)
        } else {
            0.0
        };
        let trough_floor = -(rest_depth - TROUGH_CLEARANCE).max(0.0);
        self.sea_level + (swell + swash).max(trough_floor)
    }

    pub fn swell_displacement_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> f32 {
        self.shore_surface_height_at(bed, x, z, time) - self.sea_level
    }

    pub fn inland_swell_displacement_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> f32 {
        self.puddle_surface_height_at(bed, x, z, time) - self.sea_level
    }

    pub fn flooded_surface_height_at(
        &self,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> Option<f32> {
        if self.sea_level + self.max_crest_height() < bed.spill_height(x, z) {
            None
        } else {
            Some(self.shore_surface_height_at(bed, x, z, time))
        }
    }

    fn fft_crest_span(&self) -> Option<f32> {
        let swell = self.fft_swell.as_ref()?;
        let (swell_gain, chop_gain) = self.effective_fft_strengths();
        let mut span = swell.crest_span * swell_gain.max(0.0);
        if let Some(chop) = self.fft_chop.as_ref() {
            span += chop.crest_span * chop_gain.max(0.0);
        }
        Some(span)
    }

    pub fn max_crest_height(&self) -> f32 {
        if self.fft_enabled && self.swells_enabled {
            if let Some(span) = self.fft_crest_span() {
                return span + COAST_SPAN_FLOOR;
            }
        }
        let span = self
            .effective_swells()
            .amplitude_span()
            .max(COAST_SPAN_FLOOR);
        span * COAST_SHOAL_MAX * (0.5 + self.effective_wave_energy())
    }

    pub fn set_base_level(&mut self, height: f32) -> String {
        self.base_level = height;
        format!("Water level: {height:.2}")
    }

    pub fn set_wave_energy(&mut self, energy: f32) -> String {
        self.wave_energy = energy.clamp(0.0, 1.0);
        format!("Wave energy: {:.2}", self.wave_energy)
    }

    pub fn set_refraction(&mut self, strength: f32) -> String {
        self.refraction = strength.max(0.0);
        format!("Water refraction: {:.2}", self.refraction)
    }

    pub fn set_caustic_strength(&mut self, strength: f32) -> String {
        self.caustics.strength = strength.max(0.0);
        format!("Caustic strength: {:.2}", self.caustics.strength)
    }

    pub fn set_dye_color(&mut self, band: DyeBand, color: Vec3) -> String {
        let color = color.clamp(Vec3::ZERO, Vec3::splat(1.0));
        match band {
            DyeBand::Shallow => self.dye.shallow = color,
            DyeBand::Deep => self.dye.deep = color,
        }
        format!("Water {}: {color:?}", band.name())
    }

    pub fn set_swell_strength(&mut self, strength: f32) -> String {
        self.swell_strength = strength.clamp(0.0, 2.0);
        format!("Swell strength: {:.2}", self.swell_strength)
    }

    pub fn set_chop_strength(&mut self, strength: f32) -> String {
        self.chop_strength = strength.clamp(0.0, 2.0);
        format!("Chop strength: {:.2}", self.chop_strength)
    }

    pub fn toggle_tides(&mut self) -> String {
        self.tides_enabled = !self.tides_enabled;
        format!("Tides: {}", if self.tides_enabled { "on" } else { "off" })
    }

    pub fn toggle_swells(&mut self) -> String {
        self.swells_enabled = !self.swells_enabled;
        format!("Swells: {}", if self.swells_enabled { "on" } else { "off" })
    }

    pub fn toggle_fft(&mut self) -> String {
        self.fft_enabled = !self.fft_enabled;
        format!("FFT water: {}", if self.fft_enabled { "on" } else { "off" })
    }

    pub fn toggle_wetness(&mut self) -> String {
        self.wetness_enabled = !self.wetness_enabled;
        format!("Wet sand: {}", if self.wetness_enabled { "on" } else { "off" })
    }

    pub fn toggle_coast(&mut self) -> String {
        self.coast_enabled = !self.coast_enabled;
        format!("Coastal waves: {}", if self.coast_enabled { "on" } else { "off" })
    }

    pub fn set_coast_swash(&mut self, amplitude: f32) -> String {
        self.swash_amplitude = amplitude.max(0.0);
        format!("Coast swash: {:.2}", self.swash_amplitude)
    }

    pub fn set_feather_depth(&mut self, depth: f32) -> String {
        self.feather_depth = depth.max(0.0);
        format!("Shore feather: {:.2}", self.feather_depth)
    }
}

const CLIPMAP_BASE_STEP: f32 = 0.5;
const CLIPMAP_RING_CELLS: u32 = 64;
const CLIPMAP_RINGS: u32 = 9;
const CLIPMAP_HOLE: u32 = CLIPMAP_RING_CELLS / 4;
const HOLE_SHIFT: i32 = 1;
const HOLE_AXES: i32 = 2 * HOLE_SHIFT + 1;
const HOLE_VARIANTS: usize = (HOLE_AXES * HOLE_AXES) as usize;
const EMPTY_SDF: f32 = 1.0e6;
const SWASH_RUNUP_CLEARANCE: f32 = 0.05;
const SURGE_TIDE_INTERACTION: f32 = 0.5;
const TROUGH_CLEARANCE: f32 = 0.03;
const WETNESS_DECAY: f32 = 0.01;
const COAST_SPAN_FLOOR: f32 = 0.05;
const COAST_SHOAL_MAX: f32 = 2.5;
const COAST_SWASH_SPEED: f32 = 1.6;
const COAST_SWASH_WAVELENGTH: f32 = 7.0;
const COAST_FOAM_BANDS: f32 = 0.8;
const COAST_LAP_SCALE: f32 = 0.18;
const COAST_WOBBLE_RATE: f32 = 0.13;
const WHITECAP_BASE: f32 = 0.2;
const WHITECAP_ENERGY: f32 = 0.6;
const SUN_RADIANCE_PER_LUX: f32 = 3.0 / bevy::light::light_consts::lux::AMBIENT_DAYLIGHT;

const SWELLS: SwellSet = SwellSet {
    count: 3,
    pad0: 0,
    pad1: 0,
    pad2: 0,
    waves: [
        SwellWave {
            direction: Vec2::new(0.943, 0.330),
            amplitude: 0.11,
            wavelength: 17.0,
            speed: 2.6,
            steepness: 0.22,
            pad0: 0.0,
            pad1: 0.0,
        },
        SwellWave {
            direction: Vec2::new(-0.371, 0.928),
            amplitude: 0.07,
            wavelength: 11.0,
            speed: 2.0,
            steepness: 0.18,
            pad0: 0.0,
            pad1: 0.0,
        },
        SwellWave {
            direction: Vec2::new(0.658, -0.752),
            amplitude: 0.045,
            wavelength: 6.5,
            speed: 1.5,
            steepness: 0.12,
            pad0: 0.0,
            pad1: 0.0,
        },
        SwellWave {
            direction: Vec2::ZERO,
            amplitude: 0.0,
            wavelength: 1.0,
            speed: 0.0,
            steepness: 0.0,
            pad0: 0.0,
            pad1: 0.0,
        },
    ],
};

pub fn terrain_gradient(bed: &dyn SeaBed, x: f32, z: f32) -> Vec2 {
    let step = bed.texel().max_element().max(1.0);
    Vec2::new(
        (bed.ground_height(x + step, z) - bed.ground_height(x - step, z)) / (2.0 * step),
        (bed.ground_height(x, z + step) - bed.ground_height(x, z - step)) / (2.0 * step),
    )
}

pub fn coast_phase_at(
    bed: &dyn SeaBed,
    sea_level: f32,
    coast: &WaterCoast,
    x: f32,
    z: f32,
    time: f32,
) -> f32 {
    let gradient = terrain_gradient(bed, x, z);
    let slope = gradient.length().max(COAST_SLOPE_FLOOR);
    let shore_coord = (sea_level - bed.ground_height(x, z)) / slope;
    let k = TAU / coast.swash_wavelength.max(0.5);
    let wobble_arg = x * COAST_WOBBLE.x + z * COAST_WOBBLE.y + time * COAST_WOBBLE_RATE;
    k * (shore_coord + coast.swash_speed * time) + 0.4 * wobble_arg.sin()
}

fn empty_sdf_image(images: &mut Assets<Image>) -> Handle<Image> {
    let bytes: Vec<u8> = [EMPTY_SDF; 8]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    images.add(Image::new(
        Extent3d {
            width: 2,
            height: 2,
            depth_or_array_layers: 2,
        },
        TextureDimension::D3,
        bytes,
        TextureFormat::R32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    ))
}

fn terrain_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    })
}

fn placeholder_terrain_image(images: &mut Assets<Image>) -> Handle<Image> {
    let bytes: Vec<u8> = [-1.0e4f32, 1.0e4].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        bytes,
        TextureFormat::Rg32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    images.add(image)
}

pub fn terrain_field_image(resolution: UVec2, heights: &[f32], spill: &[f32]) -> Image {
    let data: Vec<u8> = heights
        .iter()
        .zip(spill)
        .flat_map(|(height, spill)| [height.to_le_bytes(), spill.to_le_bytes()].concat())
        .collect();
    let mut image = Image::new(
        Extent3d {
            width: resolution.x,
            height: resolution.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rg32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    image
}

pub fn scalar_field_image(resolution: UVec2, values: &[f32]) -> Image {
    let mut data = Vec::with_capacity(values.len() * 4);
    write_scalar_bytes(&mut data, values);
    let mut image = Image::new(
        Extent3d {
            width: resolution.x,
            height: resolution.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    image
}

pub fn scalar_field_matches(image: &Image, values: &[f32]) -> bool {
    image.data.as_ref().is_some_and(|bytes| {
        bytes.len() == values.len() * size_of::<f32>()
            && bytes
                .chunks_exact(size_of::<f32>())
                .zip(values)
                .all(|(chunk, value)| chunk == value.to_le_bytes())
    })
}

pub fn write_scalar_field(image: &mut Image, values: &[f32]) {
    let bytes = image.data.get_or_insert_with(Vec::new);
    write_scalar_bytes(bytes, values);
}

fn write_scalar_bytes(bytes: &mut Vec<u8>, values: &[f32]) {
    bytes.clear();
    bytes.reserve(values.len() * size_of::<f32>());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

pub fn scalar_placeholder_image(images: &mut Assets<Image>, fill: f32) -> Handle<Image> {
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        fill.to_le_bytes().to_vec(),
        TextureFormat::R32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    images.add(image)
}

#[derive(Default)]
pub struct ScalarFieldUpload {
    held: Option<(Handle<Image>, UVec2)>,
    seen: u64,
}

pub enum FieldUpdate {
    Fresh(Handle<Image>),
    Existing(Handle<Image>),
}

impl ScalarFieldUpload {
    pub fn is_current(&self, revision: u64) -> bool {
        self.seen == revision
    }

    pub fn sync(
        &mut self,
        revision: u64,
        resolution: UVec2,
        values: &[f32],
        images: &mut Assets<Image>,
    ) -> Option<FieldUpdate> {
        if self.seen == revision {
            return None;
        }
        self.seen = revision;
        if self.held.as_ref().is_none_or(|(_, held)| *held != resolution) {
            let handle = images.add(scalar_field_image(resolution, values));
            self.held = Some((handle.clone(), resolution));
            return Some(FieldUpdate::Fresh(handle));
        }
        let handle = self.held.as_ref()?.0.clone();
        if let Some(mut image) = images.get_mut(&handle) {
            if !scalar_field_matches(&image, values) {
                write_scalar_field(&mut image, values);
            }
        }
        Some(FieldUpdate::Existing(handle))
    }
}

fn ring_step(ring: u32) -> f32 {
    CLIPMAP_BASE_STEP * (1u32 << ring) as f32
}

fn ring_snap(ring: u32) -> f32 {
    2.0 * ring_step(ring)
}

fn snap_to_grid(translation: Vec2, grid: f32) -> Vec2 {
    (translation / grid).round() * grid
}

fn hole_span(off: i32) -> (i32, i32) {
    let half = CLIPMAP_RING_CELLS as i32 / 2;
    (
        half - CLIPMAP_HOLE as i32 + off,
        half + CLIPMAP_HOLE as i32 + off,
    )
}

fn hole_axis(cells: f32) -> i32 {
    cells.round().clamp(-HOLE_SHIFT as f32, HOLE_SHIFT as f32) as i32
}

fn hole_variant(offset: IVec2) -> usize {
    (offset.x + HOLE_SHIFT + HOLE_AXES * (offset.y + HOLE_SHIFT)) as usize
}

fn ring_centres(at: Vec2) -> [Vec2; CLIPMAP_RINGS as usize] {
    std::array::from_fn(|ring| snap_to_grid(at, ring_snap(ring as u32)))
}

fn ring_hole_offset(centres: &[Vec2; CLIPMAP_RINGS as usize], ring: u32) -> IVec2 {
    if ring == 0 {
        return IVec2::ZERO;
    }
    let step = ring_step(ring);
    let delta = centres[(ring - 1) as usize] - centres[ring as usize];
    IVec2::new(hole_axis(delta.x / step), hole_axis(delta.y / step))
}

fn build_water_clipmap_ring(ring: u32, offset: IVec2) -> Mesh {
    let side = CLIPMAP_RING_CELLS + 1;
    let half_cells = CLIPMAP_RING_CELLS / 2;
    let step = ring_step(ring);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for j in 0..side {
        for i in 0..side {
            positions.push([
                (i as f32 - half_cells as f32) * step,
                0.0,
                (j as f32 - half_cells as f32) * step,
            ]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([
                i as f32 / CLIPMAP_RING_CELLS as f32,
                j as f32 / CLIPMAP_RING_CELLS as f32,
            ]);
        }
    }
    let vertex = |i: u32, j: u32| -> u32 { j * side + i };
    let quad = |indices: &mut Vec<u32>, i: u32, j: u32| {
        indices.extend_from_slice(&[
            vertex(i, j),
            vertex(i, j + 1),
            vertex(i + 1, j + 1),
            vertex(i, j),
            vertex(i + 1, j + 1),
            vertex(i + 1, j),
        ]);
    };
    let stitched = ring + 1 < CLIPMAP_RINGS;
    let last = CLIPMAP_RING_CELLS - 1;
    let (near_x, far_x) = hole_span(offset.x);
    let (near_z, far_z) = hole_span(offset.y);
    let in_hole = |i: u32, j: u32| {
        ring > 0
            && (i as i32) >= near_x
            && (i as i32) < far_x
            && (j as i32) >= near_z
            && (j as i32) < far_z
    };
    for j in 0..CLIPMAP_RING_CELLS {
        for i in 0..CLIPMAP_RING_CELLS {
            if in_hole(i, j) {
                continue;
            }
            let on_border = i == 0 || i == last || j == 0 || j == last;
            if !stitched || !on_border {
                quad(&mut indices, i, j);
            }
        }
    }
    if stitched {
        stitch_ring_border(&mut indices, &vertex, last);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn stitch_ring_border(indices: &mut Vec<u32>, vertex: &impl Fn(u32, u32) -> u32, last: u32) {
    for t in (0..CLIPMAP_RING_CELLS).step_by(2) {
        let near = t == 0;
        let far = t == last - 1;
        let (a, b, c) = (vertex(0, t), vertex(0, t + 2), vertex(1, t + 1));
        indices.extend_from_slice(&[a, b, c]);
        if !near {
            indices.extend_from_slice(&[a, c, vertex(1, t)]);
        }
        if !far {
            indices.extend_from_slice(&[b, vertex(1, t + 2), c]);
        }
        let (a, b, c) = (vertex(last + 1, t), vertex(last + 1, t + 2), vertex(last, t + 1));
        indices.extend_from_slice(&[a, c, b]);
        if !near {
            indices.extend_from_slice(&[a, vertex(last, t), c]);
        }
        if !far {
            indices.extend_from_slice(&[b, c, vertex(last, t + 2)]);
        }
        let (a, b, c) = (vertex(t, 0), vertex(t + 2, 0), vertex(t + 1, 1));
        indices.extend_from_slice(&[a, c, b]);
        if !near {
            indices.extend_from_slice(&[a, vertex(t, 1), c]);
        }
        if !far {
            indices.extend_from_slice(&[b, c, vertex(t + 2, 1)]);
        }
        let (a, b, c) = (vertex(t, last + 1), vertex(t + 2, last + 1), vertex(t + 1, last));
        indices.extend_from_slice(&[a, b, c]);
        if !near {
            indices.extend_from_slice(&[a, c, vertex(t, last)]);
        }
        if !far {
            indices.extend_from_slice(&[b, vertex(t + 2, last), c]);
        }
    }
}

pub struct WaterPlugin;

impl Plugin for WaterPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SeaState>()
            .init_resource::<SeaViewer>()
            .add_systems(Startup, setup_water_surface)
            .add_systems(
                Update,
                (
                    sync_sea_sun,
                    drive_sea_level,
                    poll_fft_bake,
                    sync_water_clipmap,
                    align_sea_ring_holes,
                    sync_water_params,
                    sync_wetness,
                )
                    .chain(),
            );
    }
}

fn setup_water_surface(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut water_materials: ResMut<Assets<WaterMaterial>>,
    sea_state: Res<SeaState>,
) {
    let placeholder = images.add(fft_placeholder_image());
    let material = water_materials.add(WaterMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            alpha_mode: AlphaMode::Opaque,
            cull_mode: None,
            double_sided: true,
            specular_transmission: 1.0,
            ior: 1.333,
            perceptual_roughness: 0.025,
            reflectance: 0.35,
            thickness: 0.1,
            attenuation_distance: f32::INFINITY,
            attenuation_color: Color::WHITE,
            ..default()
        },
        extension: WaterMaterialExt {
            params: WaterParams {
                refraction: sea_state.refraction,
                ..default()
            },
            swells: sea_state.effective_swells(),
            detail_settings: sea_state.detail,
            dye_settings: sea_state.dye,
            caustics_settings: sea_state.caustics,
            body_volume: SdfVolume::from_bounds(
                Vec3::splat(-0.5),
                Vec3::splat(0.5),
                Vec3::splat(2.0),
            ),
            body_sdf: empty_sdf_image(&mut images),
            terrain_height: placeholder_terrain_image(&mut images),
            flood_depth: scalar_placeholder_image(&mut images, 1.0),
            swell_displacement: placeholder.clone(),
            swell_derivatives: placeholder.clone(),
            chop_displacement: placeholder.clone(),
            chop_derivatives: placeholder.clone(),
            ..default()
        },
    });
    commands.insert_resource(WaterSurface {
        material: material.clone(),
    });
    commands.insert_resource(FftWaterTextures {
        ready: false,
        swell_displacement: placeholder.clone(),
        swell_derivatives: placeholder.clone(),
        chop_displacement: placeholder.clone(),
        chop_derivatives: placeholder,
    });
    commands.insert_resource(spawn_fft_bake());
    for ring in 0..CLIPMAP_RINGS {
        let base = (
            Name::new(format!("Sea Ring {ring}")),
            Sea,
            SeaRing(ring),
            Transform::from_xyz(0.0, sea_state.sea_level, 0.0),
            MeshMaterial3d(material.clone()),
            NotShadowCaster,
        );
        if ring == 0 {
            let mesh = meshes.add(build_water_clipmap_ring(0, IVec2::ZERO));
            commands.spawn((base, Mesh3d(mesh)));
            continue;
        }
        let variants: [Handle<Mesh>; HOLE_VARIANTS] = std::array::from_fn(|index| {
            let offset = IVec2::new(
                index as i32 % HOLE_AXES - HOLE_SHIFT,
                index as i32 / HOLE_AXES - HOLE_SHIFT,
            );
            meshes.add(build_water_clipmap_ring(ring, offset))
        });
        let mesh = variants[hole_variant(IVec2::ZERO)].clone();
        commands.spawn((
            base,
            Mesh3d(mesh),
            SeaRingHole {
                variants,
                offset: IVec2::ZERO,
            },
        ));
    }
}

fn poll_fft_bake(
    mut commands: Commands,
    receiver: Option<Res<FftBakeReceiver>>,
    mut images: ResMut<Assets<Image>>,
    textures: Option<ResMut<FftWaterTextures>>,
    mut sea_state: ResMut<SeaState>,
) {
    let Some(receiver) = receiver else {
        return;
    };
    let baked = match receiver.receiver.lock() {
        Ok(guard) => match guard.try_recv() {
            Ok(baked) => Some(baked),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                error!("FFT bake thread ended without a result; the surface stays on swell fallback");
                commands.remove_resource::<FftBakeReceiver>();
                return;
            }
        },
        Err(_) => {
            error!("FFT bake receiver lock poisoned; the surface stays on swell fallback");
            commands.remove_resource::<FftBakeReceiver>();
            return;
        }
    };
    let Some((swell, chop)) = baked else {
        return;
    };
    info!(
        "FFT bake ready: swell {}x{}x{} frames, chop {}x{}x{} frames",
        swell.resolution, swell.frames, swell.mip_levels, chop.resolution, chop.frames, chop.mip_levels
    );
    let swell_displacement_image = fft_displacement_image(&swell);
    let swell_derivatives_image = fft_derivatives_image(&swell);
    let chop_displacement_image = fft_displacement_image(&chop);
    let chop_derivatives_image = fft_derivatives_image(&chop);
    let swell_displacement = images.add(swell_displacement_image);
    let swell_derivatives = images.add(swell_derivatives_image);
    let chop_displacement = images.add(chop_displacement_image);
    let chop_derivatives = images.add(chop_derivatives_image);
    if let Some(mut textures) = textures {
        textures.ready = true;
        textures.swell_displacement = swell_displacement;
        textures.swell_derivatives = swell_derivatives;
        textures.chop_displacement = chop_displacement;
        textures.chop_derivatives = chop_derivatives;
    }
    sea_state.fft_swell = Some(swell.swell_field);
    sea_state.fft_chop = Some(chop.swell_field);
    commands.remove_resource::<FftBakeReceiver>();
}

fn sea_level_at(sea: &SeaState, tide_phase: Option<f32>) -> (f32, f32) {
    let phase = tide_phase.unwrap_or(0.0);
    let (tide, tide_rate) = match tide_phase {
        Some(phase) => (
            sea.tide_amplitude * phase.sin(),
            sea.tide_amplitude * (TAU / sea.tide_period) * phase.cos(),
        ),
        None => (0.0, 0.0),
    };
    let surge_rise = 1.0 + SURGE_TIDE_INTERACTION * phase.sin();
    (
        sea.base_level + tide + sea.storm_surge * surge_rise,
        tide_rate + sea.storm_surge_rate * surge_rise,
    )
}

fn drive_sea_level(time: Res<Time>, mut sea_state: ResMut<SeaState>) {
    let phase = sea_state
        .tides_enabled
        .then_some(TAU * time.elapsed_secs() / sea_state.tide_period);
    let (level, rate) = sea_level_at(&sea_state, phase);
    sea_state.sea_level = level;
    sea_state.level_rate = rate;
    let wet_target = sea_state.sea_level + sea_state.effective_swash_amplitude() + SWASH_RUNUP_CLEARANCE;
    sea_state.wetness_height =
        wet_target.max(sea_state.wetness_height - WETNESS_DECAY * time.delta_secs());
}

fn sync_sea_sun(
    lights: Query<(Ref<'_, DirectionalLight>, Ref<'_, Transform>)>,
    mut sea_state: ResMut<SeaState>,
) {
    let Some((light, transform)) = lights.iter().next() else {
        return;
    };
    if !light.is_changed() && !transform.is_changed() {
        return;
    }
    sea_state.optics.sun_direction = -*transform.forward();
    sea_state.optics.sun_illuminance =
        light.color.to_linear().to_vec3() * (light.illuminance * SUN_RADIANCE_PER_LUX);
}

fn sync_water_clipmap(
    viewer: Res<SeaViewer>,
    sea_state: Res<SeaState>,
    mut sea: Query<(&SeaRing, &mut Transform)>,
) {
    let at = Vec2::new(viewer.position.x, viewer.position.z);
    let centres = ring_centres(at);
    for (ring, mut transform) in &mut sea {
        let Some(&centre) = centres.get(ring.0 as usize) else {
            continue;
        };
        transform.translation = Vec3::new(centre.x, sea_state.sea_level, centre.y);
    }
}

fn align_sea_ring_holes(
    viewer: Res<SeaViewer>,
    mut holes: Query<(&SeaRing, &mut SeaRingHole, &mut Mesh3d)>,
) {
    let at = Vec2::new(viewer.position.x, viewer.position.z);
    let centres = ring_centres(at);
    for (ring, mut hole, mut mesh) in &mut holes {
        let offset = ring_hole_offset(&centres, ring.0);
        if offset == hole.offset {
            continue;
        }
        hole.offset = offset;
        mesh.0 = hole.variants[hole_variant(offset)].clone();
    }
}

fn sync_water_params(
    time: Res<Time>,
    sea_state: Res<SeaState>,
    surface: Option<Res<WaterSurface>>,
    fft_textures: Option<Res<FftWaterTextures>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some(mut material) = materials.get_mut(&surface.material) else {
        return;
    };
    let mut params = material.extension.params;
    params.time = time.elapsed_secs();
    params.water_height = sea_state.sea_level;
    params.wave_energy = sea_state.effective_wave_energy();
    params.refraction = sea_state.refraction;
    params.optics = sea_state.optics;
    material.extension.params = params;
    material.extension.swells = sea_state.effective_swells();
    material.extension.detail_settings = sea_state.detail;
    material.extension.dye_settings = sea_state.dye;
    material.extension.caustics_settings = sea_state.caustics;
    material.extension.coast_settings = sea_state.coast_uniform();
    material.extension.coast = sea_state.coast_enabled;

    let (swell_strength, chop_strength) = sea_state.effective_fft_strengths();
    let mut fft_params = material.extension.fft_params;
    fft_params.swell_strength = swell_strength;
    fft_params.chop_strength = chop_strength;
    fft_params.whitecap_gain =
        WHITECAP_BASE + WHITECAP_ENERGY * sea_state.effective_wave_energy();
    material.extension.fft_params = fft_params;
    if let Some(textures) = fft_textures {
        if textures.ready {
            material.extension.swell_displacement = textures.swell_displacement.clone();
            material.extension.swell_derivatives = textures.swell_derivatives.clone();
            material.extension.chop_displacement = textures.chop_displacement.clone();
            material.extension.chop_derivatives = textures.chop_derivatives.clone();
        }
        material.extension.fft =
            textures.ready && sea_state.fft_enabled && sea_state.swells_enabled;
    }
}

fn sync_wetness(
    sea_state: Res<SeaState>,
    surface: Option<Res<WetSandSurface>>,
    mut materials: ResMut<Assets<WetSandMaterial>>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some(mut material) = materials.get_mut(&surface.material) else {
        return;
    };
    let enabled = sea_state.wetness_enabled;
    material.extension.wetness.height = if enabled {
        sea_state.wetness_height
    } else {
        f32::MIN
    };
    material.extension.wetness.map_gain = if enabled { 1.0 } else { 0.0 };
}

pub fn flip_material_flag(
    surface: Option<&WaterSurface>,
    materials: &mut Assets<WaterMaterial>,
    label: &str,
    flag: impl FnOnce(&mut WaterMaterialExt) -> &mut bool,
) -> Option<String> {
    let surface = surface?;
    let mut material = materials.get_mut(&surface.material)?;
    let value = flag(&mut material.extension);
    *value = !*value;
    Some(format!("{label}: {}", if *value { "on" } else { "off" }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;
    use bevy_shader_kit::{WetSandExt, bake_band, FftBandConfig};

    struct FlatShore {
        ground: f32,
        spill: f32,
    }

    impl FlatShore {
        fn new(ground: f32, spill: f32) -> Self {
            Self { ground, spill }
        }
    }

    impl SeaBed for FlatShore {
        fn ground_height(&self, _x: f32, _z: f32) -> f32 {
            self.ground
        }

        fn spill_height(&self, _x: f32, _z: f32) -> f32 {
            self.spill
        }

        fn texel(&self) -> Vec2 {
            Vec2::ONE
        }
    }

    #[test]
    fn tides_off_hold_the_sea_level() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                base_level: 0.5,
                sea_level: 0.5,
                tides_enabled: false,
                ..default()
            })
            .init_resource::<SeaViewer>()
            .add_systems(Update, (drive_sea_level, sync_water_clipmap).chain());
        let sea = app
            .world_mut()
            .spawn((Sea, SeaRing(0), Transform::default()))
            .id();
        for _ in 0..8 {
            app.update();
        }
        let state = app.world().resource::<SeaState>();
        assert_eq!(state.sea_level, 0.5);
        assert_eq!(state.level_rate, 0.0);
        let transform = app.world().get::<Transform>(sea).unwrap();
        assert_eq!(transform.translation, Vec3::new(0.0, 0.5, 0.0));
    }

    #[test]
    fn the_clipmap_follows_the_viewer() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState {
                sea_level: -0.25,
                ..default()
            })
            .insert_resource(SeaViewer {
                position: Vec3::new(13.0, 4.0, -7.0),
            })
            .add_systems(Update, sync_water_clipmap);
        let sea = app
            .world_mut()
            .spawn((Sea, SeaRing(0), Transform::default()))
            .id();
        app.update();
        let transform = app.world().get::<Transform>(sea).unwrap();
        assert_eq!(transform.translation, Vec3::new(13.0, -0.25, -7.0));
    }

    #[test]
    fn every_ring_lands_on_its_own_grid() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState {
                sea_level: -0.25,
                ..default()
            })
            .insert_resource(SeaViewer {
                position: Vec3::new(13.3, 4.0, -7.4),
            })
            .add_systems(Update, sync_water_clipmap);
        let rings: Vec<(u32, Entity)> = (0..CLIPMAP_RINGS)
            .map(|ring| {
                let entity = app
                    .world_mut()
                    .spawn((Sea, SeaRing(ring), Transform::default()))
                    .id();
                (ring, entity)
            })
            .collect();
        app.update();
        for (ring, entity) in rings {
            let translation = app.world().get::<Transform>(entity).unwrap().translation;
            assert_eq!(translation.y, -0.25);
            let step = ring_step(ring);
            for axis in [translation.x, translation.z] {
                let cells = axis / step;
                assert!(
                    (cells - cells.round()).abs() < 1.0e-3,
                    "ring {ring} left its own {step} m grid at {axis}"
                );
            }
        }
    }

    #[test]
    fn every_ring_center_locks_to_its_own_grid() {
        for ring in 0..CLIPMAP_RINGS {
            let grid = ring_snap(ring);
            let step = ring_step(ring);
            assert_eq!(grid % step, 0.0, "ring {ring} must snap on whole cells");
            for probe in 0..64 {
                let raw = Vec2::new(probe as f32 * 0.37 - 11.8, probe as f32 * -0.53 + 7.4);
                let snapped = snap_to_grid(raw, grid);
                assert_eq!(snapped.x % grid, 0.0);
                assert_eq!(snapped.y % grid, 0.0);
                assert_eq!(snapped.x % step, 0.0);
                assert_eq!(snapped.y % step, 0.0);
                assert!((snapped.x - raw.x).abs() <= grid * 0.5 + 1.0e-4);
                assert!((snapped.y - raw.y).abs() <= grid * 0.5 + 1.0e-4);
            }
        }
    }

    fn coord(v: Vec2, axis: usize) -> f32 {
        if axis == 0 {
            v.x
        } else {
            v.y
        }
    }

    fn shift(o: IVec2, axis: usize) -> i32 {
        if axis == 0 {
            o.x
        } else {
            o.y
        }
    }

    fn outer_edge(ring: u32) -> f32 {
        CLIPMAP_RING_CELLS as f32 * 0.5 * ring_step(ring)
    }

    fn hole_edge(ring: u32, off: i32, direction: f32) -> f32 {
        let (near, far) = hole_span(off);
        let cell = if direction > 0.0 { far } else { near };
        (cell - CLIPMAP_RING_CELLS as i32 / 2) as f32 * ring_step(ring)
    }

    fn edge_line(
        mesh: &Mesh,
        unit: f32,
        axis: usize,
        line: i32,
        other: usize,
        span: (i32, i32),
        shift: (i32, i32),
    ) -> std::collections::BTreeSet<i32> {
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let used: std::collections::BTreeSet<usize> = mesh.indices().unwrap().iter().collect();
        let axis_of = |a: usize| if a == 0 { 0 } else { 2 };
        let key = |p: [f32; 3], a: usize| {
            (p[axis_of(a)] / unit).round() as i32 + if a == 0 { shift.0 } else { shift.1 }
        };
        used.iter()
            .filter_map(|k| {
                let p = positions[*k];
                (key(p, axis) == line && (span.0..=span.1).contains(&key(p, other)))
                    .then(|| key(p, other))
            })
            .collect()
    }

    #[test]
    fn the_clipmap_tiles_the_world_without_gaps_or_overlap() {
        for probe in 0..64 {
            let at = Vec2::new(probe as f32 * 1.31 - 20.0, probe as f32 * -0.77 + 13.0);
            let centres = ring_centres(at);
            for axis in 0..2 {
                for direction in [1.0f32, -1.0] {
                    let mut reached = coord(centres[0], axis) + direction * outer_edge(0);
                    for ring in 1..CLIPMAP_RINGS {
                        let centre = coord(centres[ring as usize], axis);
                        let off = shift(ring_hole_offset(&centres, ring), axis);
                        let inner = centre + hole_edge(ring, off, direction);
                        assert!(
                            (inner - reached).abs() <= 1.0e-3,
                            "ring {ring} starts at {inner} where the finer ring ends at {reached} \
                             (axis {axis}, heading {direction})"
                        );
                        reached = centre + direction * outer_edge(ring);
                    }
                }
            }
        }
    }

    #[test]
    fn ring_holes_meet_the_finer_ring_vertex_for_vertex() {
        let half = CLIPMAP_RING_CELLS as i32 / 2;
        for ring in 1..CLIPMAP_RINGS {
            let unit = ring_step(ring - 1);
            let fine = build_water_clipmap_ring(ring - 1, IVec2::ZERO);
            for ox in -HOLE_SHIFT..=HOLE_SHIFT {
                for oz in -HOLE_SHIFT..=HOLE_SHIFT {
                    let offset = IVec2::new(ox, oz);
                    let coarse = build_water_clipmap_ring(ring, offset);
                    let (near_x, far_x) = hole_span(ox);
                    let (near_z, far_z) = hole_span(oz);
                    let faces = [
                        (0usize, 1usize, far_x, half, near_z, far_z, 2 * ox),
                        (0usize, 1usize, near_x, -half, near_z, far_z, 2 * ox),
                        (1usize, 0usize, far_z, half, near_x, far_x, 2 * oz),
                        (1usize, 0usize, near_z, -half, near_x, far_x, 2 * oz),
                    ];
                    for (axis, other, coarse_cell, fine_cell, from, to, along) in faces {
                        let span = ((from - half) * 2, (to - half) * 2);
                        let coarse_edge =
                            edge_line(&coarse, unit, axis, (coarse_cell - half) * 2, other, span, (0, 0));
                        let fine_edge = edge_line(
                            &fine,
                            unit,
                            axis,
                            fine_cell + along,
                            other,
                            span,
                            (2 * ox, 2 * oz),
                        );
                        assert_eq!(
                            coarse_edge, fine_edge,
                            "ring {ring} with hole {offset:?} does not butt against ring {}",
                            ring - 1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_hole_variant_cuts_the_same_hole() {
        for ring in 1..CLIPMAP_RINGS {
            let counts: Vec<usize> = (-HOLE_SHIFT..=HOLE_SHIFT)
                .flat_map(|ox| (-HOLE_SHIFT..=HOLE_SHIFT).map(move |oz| (ox, oz)))
                .map(|(ox, oz)| build_water_clipmap_ring(ring, IVec2::new(ox, oz)))
                .map(|mesh| mesh.indices().unwrap().iter().count())
                .collect();
            assert!(
                counts.windows(2).all(|pair| pair[0] == pair[1]),
                "ring {ring} hole variants disagree on size"
            );
        }
    }

    #[test]
    fn hole_offsets_land_exactly_on_the_finer_ring() {
        for probe in 0..256 {
            let at = Vec2::new(probe as f32 * 0.37 - 40.0, probe as f32 * -0.53 + 25.0);
            let centres = ring_centres(at);
            for ring in 1..CLIPMAP_RINGS {
                let step = ring_step(ring);
                let exact = (centres[(ring - 1) as usize] - centres[ring as usize]) / step;
                for axis in [exact.x, exact.y] {
                    assert!(
                        (axis - axis.round()).abs() < 1.0e-3,
                        "ring {ring} centre gap {axis} cells is off the grid"
                    );
                    assert!(
                        axis.abs() <= 1.0 + 1.0e-3,
                        "ring {ring} centre gap {axis} cells is out of reach"
                    );
                }
                let offset = ring_hole_offset(&centres, ring);
                assert_eq!(offset, IVec2::new(exact.x.round() as i32, exact.y.round() as i32));
            }
        }
    }

    #[test]
    fn ring_holes_track_the_finer_ring_as_the_viewer_moves() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState::default())
            .init_resource::<SeaViewer>()
            .add_systems(Update, (sync_water_clipmap, align_sea_ring_holes));
        let mut meshes = Assets::<Mesh>::default();
        let variants: [Handle<Mesh>; HOLE_VARIANTS] = std::array::from_fn(|index| {
            let offset = IVec2::new(
                index as i32 % HOLE_AXES - HOLE_SHIFT,
                index as i32 / HOLE_AXES - HOLE_SHIFT,
            );
            meshes.add(build_water_clipmap_ring(1, offset))
        });
        let centred = variants[hole_variant(IVec2::ZERO)].clone();
        let entity = app
            .world_mut()
            .spawn((
                Sea,
                SeaRing(1),
                Transform::default(),
                Mesh3d(centred.clone()),
                SeaRingHole {
                    variants,
                    offset: IVec2::ZERO,
                },
            ))
            .id();
        let mut swapped = 0;
        let mut previous = centred;
        for probe in 0..48 {
            let at = Vec3::new(probe as f32 * 0.7 - 8.0, 0.0, probe as f32 * -0.4 + 5.0);
            *app.world_mut().resource_mut::<SeaViewer>() = SeaViewer { position: at };
            app.update();
            let centres = ring_centres(Vec2::new(at.x, at.z));
            let want = ring_hole_offset(&centres, 1);
            let hole = app.world().get::<SeaRingHole>(entity).unwrap();
            assert_eq!(hole.offset, want, "viewer at {at} left the hole behind");
            let mesh = app.world().get::<Mesh3d>(entity).unwrap().0.clone();
            assert_eq!(mesh, hole.variants[hole_variant(want)]);
            if mesh != previous {
                swapped += 1;
                previous = mesh;
            }
        }
        assert!(swapped > 1, "the hole never moved as the viewer walked");
    }

    #[test]
    fn every_ring_triangle_faces_up() {
        for ring in 0..CLIPMAP_RINGS {
            let mesh = build_water_clipmap_ring(ring, IVec2::ZERO);
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap();
            let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
            assert!(!indices.is_empty(), "ring {ring} is empty");
            for tri in indices.chunks(3) {
                let a = Vec3::from(positions[tri[0]]);
                let b = Vec3::from(positions[tri[1]]);
                let c = Vec3::from(positions[tri[2]]);
                assert!(
                    (b - a).cross(c - a).y > 0.0,
                    "ring {ring} has a flipped triangle"
                );
            }
        }
    }

    #[test]
    fn ring_boundaries_share_the_coarse_grid() {
        for ring in 0..CLIPMAP_RINGS - 1 {
            let coarse_step = ring_step(ring + 1);
            let mesh = build_water_clipmap_ring(ring, IVec2::ZERO);
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap();
            let used: std::collections::BTreeSet<usize> = mesh.indices().unwrap().iter().collect();
            let outer = used
                .iter()
                .map(|k| positions[*k][0].abs())
                .fold(0.0f32, f32::max);
            let mut border = 0;
            for k in &used {
                let p = positions[*k];
                if p[0].abs() != outer {
                    continue;
                }
                border += 1;
                let cells = p[2] / coarse_step;
                assert!(
                    (cells - cells.round()).abs() < 1.0e-3,
                    "ring {ring} border at {} misses the {coarse_step} m grid",
                    p[2]
                );
            }
            assert!(border > 8, "ring {ring} has no stitched border");
        }
    }

    #[test]
    fn swells_off_flatten_the_surface() {
        let sea = SeaState {
            sea_level: 1.0,
            swells_enabled: false,
            ..default()
        };
        for step in 0..12 {
            let time = step as f32 * 0.7;
            assert_eq!(sea.sea_level + sea.effective_swells().height_at(4.0, -9.0, time, 0.0), 1.0);
        }
    }

    #[test]
    fn swells_off_hold_the_shore_flat_too() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 0.2,
            wave_energy: 1.0,
            swells_enabled: false,
            ..default()
        };
        for step in 0..12 {
            assert_eq!(
                sea.shore_surface_height_at(&shore, 0.0, 0.0, step as f32 * 0.35),
                0.2
            );
        }
    }

    #[test]
    fn wetness_off_writes_no_wetness() {
        let mut materials = Assets::<WetSandMaterial>::default();
        let handle = materials.add(WetSandMaterial {
            base: StandardMaterial::default(),
            extension: WetSandExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState {
                wetness_height: 3.0,
                wetness_enabled: false,
                ..default()
            })
            .insert_resource(WetSandSurface {
                material: handle.clone(),
            })
            .insert_resource(materials)
            .add_systems(Update, sync_wetness);
        app.update();
        let material = app
            .world()
            .resource::<Assets<WetSandMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(material.extension.wetness.height, f32::MIN);
        assert_eq!(material.extension.wetness.map_gain, 0.0);
    }

    #[test]
    fn water_toggles_stick_across_sync() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState::default())
            .insert_resource(WaterSurface {
                material: handle.clone(),
            })
            .insert_resource(materials)
            .add_systems(Update, (drive_sea_level, sync_water_params));
        app.world_mut().resource_mut::<SeaState>().toggle_swells();
        app.world_mut().resource_mut::<SeaState>().toggle_tides();
        for _ in 0..4 {
            app.update();
        }

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(material.extension.swells, SwellSet::default());
        let sea = app.world().resource::<SeaState>();
        assert!(!sea.tides_enabled);
        assert_eq!(sea.sea_level, sea.base_level);
    }

    #[test]
    fn a_flat_swell_set_rests_on_the_sea_level() {
        let sea = SeaState {
            sea_level: 1.5,
            swells: SwellSet::default(),
            ..default()
        };
        assert_eq!(sea.sea_level + sea.effective_swells().height_at(3.0, -8.0, 4.0, 0.0), 1.5);
    }

    #[test]
    fn the_swell_stays_inside_its_amplitudes() {
        let sea = SeaState {
            sea_level: 2.0,
            ..default()
        };
        let span = sea.swells.amplitude_span();
        for step in 0..12 {
            let time = step as f32 * 0.7;
            let height = sea.sea_level + sea.effective_swells().height_at(12.0, -30.0, time, 0.0);
            assert!(
                (height - sea.sea_level).abs() <= span + 1.0e-3,
                "the surface at t={time} left the swell envelope"
            );
        }
    }

    #[test]
    fn dry_ground_feels_no_swell() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: -1.0,
            ..default()
        };
        for step in 0..24 {
            let time = step as f32 * 0.35;
            assert_eq!(
                sea.shore_surface_height_at(&shore, 0.0, 0.0, time),
                sea.sea_level,
                "shoaling damps the swell to nothing once the ground breaks the surface (t={time})"
            );
        }
    }

    #[test]
    fn a_trough_never_opens_below_the_seabed() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 0.2,
            wave_energy: 1.0,
            ..default()
        };
        for step in 0..24 {
            let time = step as f32 * 0.35;
            assert!(
                sea.shore_surface_height_at(&shore, 0.0, 0.0, time) >= shore.ground,
                "a trough at t={time} dropped below the seabed"
            );
        }
    }

    #[test]
    fn ground_the_sea_never_reaches_stays_dry() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: -1.0,
            ..default()
        };
        assert_eq!(sea.flooded_surface_height_at(&shore, 0.0, 0.0, 1.0), None);
    }

    #[test]
    fn the_sea_floods_the_plain_once_it_spills_in() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 0.0,
            ..default()
        };
        assert!(sea.flooded_surface_height_at(&shore, 0.0, 0.0, 1.0).is_some());
    }

    #[test]
    fn the_shader_settings_reach_the_material() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                refraction: 0.9,
                detail: WaterDetail {
                    normal_gain: 1.25,
                    ..default()
                },
                dye: WaterDye {
                    beers_law: 3.5,
                    ..default()
                },
                caustics: WaterCaustics {
                    strength: 0.0,
                    ..default()
                },
                ..default()
            })
            .insert_resource(WaterSurface {
                material: handle.clone(),
            })
            .insert_resource(materials)
            .add_systems(Update, sync_water_params);
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(material.extension.params.refraction, 0.9);
        assert_eq!(material.extension.detail_settings.normal_gain, 1.25);
        assert_eq!(material.extension.dye_settings.beers_law, 3.5);
        assert_eq!(material.extension.caustics_settings.strength, 0.0);
    }

    #[test]
    fn the_surface_toggles_stick_across_sync() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let surface = WaterSurface {
            material: handle.clone(),
        };
        flip_material_flag(Some(&surface), &mut materials, "Water detail", |ext| {
            &mut ext.detail
        });
        flip_material_flag(Some(&surface), &mut materials, "Water dye", |ext| {
            &mut ext.dye
        });
        flip_material_flag(Some(&surface), &mut materials, "Water caustics", |ext| {
            &mut ext.caustics
        });
        flip_material_flag(Some(&surface), &mut materials, "Water refraction", |ext| {
            &mut ext.refract
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState::default())
            .insert_resource(WaterSurface {
                material: handle.clone(),
            })
            .insert_resource(materials)
            .add_systems(Update, sync_water_params);
        for _ in 0..4 {
            app.update();
        }

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert!(!material.extension.detail);
        assert!(!material.extension.dye);
        assert!(!material.extension.caustics);
        assert!(!material.extension.refract);
    }

    #[test]
    fn weather_presets_land_on_their_marks() {
        let calm = weather_strengths(0.0);
        let moderate = weather_strengths(0.5);
        let storm = weather_strengths(1.0);
        assert!((calm.0 - 0.10).abs() < 1e-5 && (calm.1 - 0.25).abs() < 1e-5);
        assert!((moderate.0 - 0.50).abs() < 1e-5 && (moderate.1 - 0.70).abs() < 1e-5);
        assert!((storm.0 - STORM_SWELL).abs() < 1e-5 && (storm.1 - STORM_CHOP).abs() < 1e-5);
        for step in 0..10 {
            let lower = weather_strengths(step as f32 * 0.1);
            let upper = weather_strengths(step as f32 * 0.1 + 0.1);
            assert!(upper.0 >= lower.0 && upper.1 >= lower.1, "weather must ramp up");
        }
    }

    #[test]
    fn settled_weather_leaves_the_sea_as_it_found_it() {
        let (swell, chop) = weather_gains(0.5);
        assert!(
            (swell - 1.0).abs() < 1e-5 && (chop - 1.0).abs() < 1e-5,
            "moderate weather is what the default sea already shows"
        );
        let sea = SeaState::default();
        assert_eq!(sea.effective_wave_energy(), sea.wave_energy);
    }

    #[test]
    fn a_storm_raises_every_wave_measure_at_once() {
        let (swell_gain, chop_gain) = weather_gains(1.0);
        let sea = SeaState {
            swell_gain,
            chop_gain,
            ..default()
        };
        let (swell, chop) = sea.effective_fft_strengths();
        assert!(
            (swell - STORM_SWELL).abs() < 1e-5,
            "the swell grows to the storm strength"
        );
        assert!(
            (chop - STORM_CHOP).abs() < 1e-5,
            "and the chop grows with it"
        );
        let energy = sea.effective_wave_energy();
        assert!(
            sea.wave_energy < energy && energy <= 1.0,
            "whitecaps follow the swell, capped at full energy"
        );
    }

    fn surge_sea() -> SeaState {
        SeaState {
            base_level: -0.1,
            tide_amplitude: 0.6,
            storm_surge: 0.4,
            storm_surge_rate: 0.01,
            ..default()
        }
    }

    #[test]
    fn a_storm_surge_piles_the_water_above_the_tide() {
        let (level, rate) = sea_level_at(&surge_sea(), None);
        assert!(
            (level - 0.3).abs() < 1e-5,
            "with no tide the surge is a plain lift, got {level}"
        );
        assert!(
            (rate - 0.01).abs() < 1e-5,
            "a rising surge still drives the currents, got {rate}"
        );
    }

    #[test]
    fn the_surge_rides_highest_on_the_high_tide() {
        let sea = surge_sea();
        let high = sea_level_at(&sea, Some(TAU / 4.0)).0 - (sea.base_level + sea.tide_amplitude);
        let low = sea_level_at(&sea, Some(3.0 * TAU / 4.0)).0 - (sea.base_level - sea.tide_amplitude);
        assert!(
            (high - 0.6).abs() < 1e-5 && (low - 0.2).abs() < 1e-5,
            "the same wind lifts far more water on a high tide, got {high} against {low}"
        );
    }

    #[test]
    fn the_fft_toggle_sticks() {
        let mut sea = SeaState::default();
        sea.toggle_fft();
        assert!(!sea.fft_enabled);
        sea.toggle_fft();
        assert!(sea.fft_enabled);
    }

    #[test]
    fn swells_off_zero_the_fft_strengths() {
        let sea = SeaState {
            swells_enabled: false,
            ..default()
        };
        assert_eq!(sea.effective_fft_strengths(), (0.0, 0.0));
        assert!(sea.fft_wave_height_at(2.0, 3.0, 1.0).is_none());
    }

    #[test]
    fn the_fft_swell_drives_the_shore_height() {
        let band = bake_band(&FftBandConfig {
            tile_size: 8.0,
            resolution: 16,
            frames: 4,
            loop_period: 2.0,
            wind_speed: 10.0,
            wind_direction: Vec2::X,
            fetch: 100.0,
            directional_spread: 4.0,
            min_wavelength: 1.0,
            max_wavelength: 8.0,
            choppiness: 1.0,
            amplitude: 1.0,
            seed: 7,
        });
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 5.0,
            swell_strength: 1.0,
            fft_swell: Some(band.swell_field.clone()),
            coast_enabled: false,
            ..default()
        };
        let mut heights = Vec::new();
        for step in 0..8 {
            let time = step as f32 * 0.3;
            let height = sea.shore_surface_height_at(&shore, 3.0, -4.0, time);
            assert!(height.is_finite());
            heights.push(height);
        }
        assert!(
            heights.windows(2).any(|pair| (pair[1] - pair[0]).abs() > 1e-4),
            "the fft swell must move the shore surface"
        );
        let start = sea.shore_surface_height_at(&shore, 3.0, -4.0, 0.0);
        let looped = sea.shore_surface_height_at(&shore, 3.0, -4.0, band.loop_period);
        assert!((start - looped).abs() < 1e-4, "the loop must close at the shore too");
    }

    fn band_field(min_wavelength: f32, max_wavelength: f32, seed: u32) -> FftSwellField {
        bake_band(&FftBandConfig {
            tile_size: 24.0,
            resolution: 32,
            frames: 4,
            loop_period: 4.0,
            wind_speed: 10.0,
            wind_direction: Vec2::X,
            fetch: 100.0,
            directional_spread: 4.0,
            min_wavelength,
            max_wavelength,
            choppiness: 1.0,
            amplitude: 1.0,
            seed,
        })
        .swell_field
    }

    #[test]
    fn chop_roughens_the_surface_a_hull_reads() {
        let long = band_field(12.0, 24.0, 7);
        let swell_only = SeaState {
            swell_strength: 1.0,
            fft_swell: Some(long.clone()),
            ..default()
        };
        let with_chop = SeaState {
            swell_strength: 1.0,
            chop_strength: 1.0,
            fft_swell: Some(long),
            fft_chop: Some(band_field(2.0, 6.0, 21)),
            ..default()
        };
        let roughness = |sea: &SeaState| {
            let mut total = 0.0;
            for step in 0..24 {
                let x = step as f32 * 1.7;
                let here = sea.fft_wave_height_at(x, x * 0.5, 0.4).unwrap();
                let beside = sea.fft_wave_height_at(x + 1.0, x * 0.5, 0.4).unwrap();
                total += (beside - here).abs();
            }
            total
        };
        assert!(
            roughness(&with_chop) > roughness(&swell_only),
            "a hull must feel the short waves, not only the swell"
        );
    }

    #[test]
    fn fft_troughs_never_dip_below_a_shelving_shore() {
        let mut config = FftBandConfig::SWELL;
        config.frames = 8;
        config.resolution = 64;
        let band = bake_band(&config);
        let sea = SeaState {
            sea_level: 0.0,
            swell_strength: 1.0,
            fft_swell: Some(band.swell_field.clone()),
            ..default()
        };
        let mut deepest_swell = 0.0f32;
        for step in 0..16 {
            let time = step as f32 * 0.4;
            for depth_step in 0..17 {
                let depth = depth_step as f32 * 0.25;
                let ground = -depth;
                let shore = FlatShore::new(ground, ground);
                let height = sea.shore_surface_height_at(&shore, 2.0, -3.0, time);
                assert!(
                    height >= ground - 1.0e-3,
                    "trough {height} dipped below ground {ground} at rest depth {depth}"
                );
                deepest_swell = deepest_swell.max((height - ground).abs());
            }
        }
        assert!(
            deepest_swell > 0.05,
            "the meter-scale swell went missing at the shore ({deepest_swell})"
        );
    }

    #[test]
    fn fft_strengths_reach_the_material() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                swell_strength: 0.9,
                chop_strength: 0.4,
                ..default()
            })
            .insert_resource(WaterSurface {
                material: handle.clone(),
            })
            .insert_resource(FftWaterTextures {
                ready: false,
                ..default()
            })
            .insert_resource(materials)
            .add_systems(Update, sync_water_params);
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert!((material.extension.fft_params.swell_strength - 0.9).abs() < 1e-6);
        assert!((material.extension.fft_params.chop_strength - 0.4).abs() < 1e-6);
        assert!(!material.extension.fft, "fft stays off until the bake lands");
    }

    #[test]
    fn the_sea_faces_the_way_the_light_arrives_from() {
        use bevy::light::light_consts::lux;
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<SeaState>()
            .world_mut()
            .spawn((
                DirectionalLight {
                    illuminance: lux::AMBIENT_DAYLIGHT,
                    ..default()
                },
                Transform::from_xyz(0.0, 5.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y),
            ));
        app.add_systems(Update, sync_sea_sun);
        app.update();

        let optics = &app.world().resource::<SeaState>().optics;
        assert!(
            optics.sun_direction.dot(Vec3::Y) > 0.99,
            "a light shining straight down means the sun is overhead"
        );
        assert!(
            (optics.sun_illuminance.x - 3.0).abs() < 1.0e-3,
            "the default daylight lux maps back onto the water's in-scatter range"
        );
    }

    fn swash_spread(sea: &SeaState, shore: &FlatShore) -> f32 {
        let mut low = f32::MAX;
        let mut high = f32::MIN;
        for step in 0..24 {
            let height = sea.shore_surface_height_at(shore, 0.0, 0.0, step as f32 * 0.3);
            low = low.min(height);
            high = high.max(height);
        }
        high - low
    }

    #[test]
    fn the_coastal_swash_laps_the_shore() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 0.1,
            ..default()
        };
        assert!(
            swash_spread(&sea, &shore) > 0.05,
            "the swash must move the shoreline up and down the beach"
        );
        for step in 0..24 {
            let height = sea.shore_surface_height_at(&shore, 0.0, 0.0, step as f32 * 0.3);
            assert!(height >= -1.0e-3, "the swash opened a hole below the sand at t={step}");
        }
    }

    #[test]
    fn the_coastal_swash_scales_with_wave_energy() {
        let shore = FlatShore::new(0.0, 0.0);
        let calm = SeaState {
            sea_level: 0.1,
            wave_energy: 0.0,
            ..default()
        };
        let storm = SeaState {
            sea_level: 0.1,
            wave_energy: 1.0,
            ..default()
        };
        assert!(
            swash_spread(&storm, &shore) > swash_spread(&calm, &shore) + 0.05,
            "a storm must lap further up the beach than a calm sea"
        );
    }

    #[test]
    fn the_coastal_swash_freezes_when_swells_are_off() {
        let shore = FlatShore::new(0.0, 0.0);
        let sea = SeaState {
            sea_level: 0.1,
            swells_enabled: false,
            ..default()
        };
        for step in 0..12 {
            assert_eq!(
                sea.shore_surface_height_at(&shore, 0.0, 0.0, step as f32 * 0.35),
                0.1,
                "with the swells off, the coast must hold the shoreline flat"
            );
        }
    }

    #[test]
    fn the_coast_uniform_tracks_the_sea_state() {
        let sea = SeaState {
            swash_amplitude: 0.2,
            feather_depth: 0.3,
            wave_energy: 1.0,
            ..default()
        };
        let coast = sea.coast_uniform();
        assert!((coast.swash_amplitude - 0.3).abs() < 1.0e-6);
        assert!((coast.feather_depth - 0.3).abs() < 1.0e-6);
        assert!(coast.swash_reach >= sea.max_crest_height() - 1.0e-6);
    }

    #[test]
    fn the_coast_settings_reach_the_material() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                feather_depth: 0.25,
                ..default()
            })
            .insert_resource(WaterSurface {
                material: handle.clone(),
            })
            .insert_resource(materials)
            .add_systems(Update, (drive_sea_level, sync_water_params).chain());
        app.update();
        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert!((material.extension.coast_settings.feather_depth - 0.25).abs() < 1.0e-6);
        assert!(material.extension.coast);
    }

    #[test]
    fn the_wet_sand_reaches_above_the_swash() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                base_level: 0.0,
                tides_enabled: false,
                ..default()
            })
            .add_systems(Update, drive_sea_level);
        app.update();
        let sea = app.world().resource::<SeaState>();
        assert!(
            sea.wetness_height >= sea.sea_level + sea.effective_swash_amplitude(),
            "the wet band must cover the highest the swash can reach"
        );
    }

    #[test]
    fn the_upload_creates_an_image_then_reuses_it_across_revisions() {
        let mut images = Assets::<Image>::default();
        let mut upload = ScalarFieldUpload::default();
        let values = [0.0f32, 1.0, 2.0, 3.0];
        let FieldUpdate::Fresh(handle) = upload
            .sync(1, UVec2::splat(2), &values, &mut images)
            .expect("the first sync must create the image")
        else {
            panic!("the first sync must report a fresh image");
        };
        assert!(scalar_field_matches(images.get(&handle).unwrap(), &values));
        assert!(upload.is_current(1));
        assert!(
            upload
                .sync(1, UVec2::splat(2), &values, &mut images)
                .is_none(),
            "an unchanged revision must not touch the image"
        );
        let FieldUpdate::Existing(reused) = upload
            .sync(2, UVec2::splat(2), &[9.0; 4], &mut images)
            .expect("a revision bump must reuse the image")
        else {
            panic!("a revision bump must reuse the image");
        };
        assert_eq!(reused, handle);
        assert!(scalar_field_matches(images.get(&handle).unwrap(), &[9.0; 4]));
    }

    #[test]
    fn the_upload_rebuilds_the_image_when_the_resolution_changes() {
        let mut images = Assets::<Image>::default();
        let mut upload = ScalarFieldUpload::default();
        let FieldUpdate::Fresh(first) = upload
            .sync(1, UVec2::splat(2), &[0.0; 4], &mut images)
            .expect("the first sync must create the image")
        else {
            panic!("the first sync must report a fresh image");
        };
        let FieldUpdate::Fresh(second) = upload
            .sync(2, UVec2::splat(4), &[0.0; 16], &mut images)
            .expect("a resolution change must rebuild the image")
        else {
            panic!("a resolution change must rebuild the image");
        };
        assert_ne!(first, second);
    }
}
