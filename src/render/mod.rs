use std::f32::consts::TAU;

use bevy::{
    asset::{RenderAssetUsages, uuid::Uuid},
    mesh::MeshVertexBufferLayoutRef,
    pbr::{
        ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
        StandardMaterial,
    },
    prelude::*,
    render::{
        RenderApp, extract_component::ExtractComponent,
        render_resource::{AsBindGroup, BindGroupLayoutDescriptor, Extent3d, RenderPipelineDescriptor, ShaderType, SpecializedMeshPipelineError, TextureDimension, TextureFormat, encase::DynamicStorageBuffer},
        storage::ShaderBuffer,
    },
    shader::{Shader, ShaderDefVal, ShaderRef},
};

pub use bevy_shader_kit::grid::WorldField;
use bevy_shader_kit::field::SdfVolume;
use bevy_shader_kit::math::{lerp, smoothstep};
use bevy_shader_kit::params::DynamicParamBuffer;
use bevy_shader_kit::shader_override::shader_override_uuid;
use bevy::light::NotShadowCaster;
use bevy_shader_kit::{
    PostProcessEffect, ShaderBlueprint, ShaderHook, ShaderSlot, source_blueprint_in,
};

use crate::bodies::vt::vt_tile_world_size;
use crate::bodies::vt_atlas::VtFrameParams;
use crate::bodies::{WaterBodies, WaterBodyMaterial};
use crate::ocean::SeaState;
use crate::ocean::quality::WaterQualityConfig;
use crate::ocean::fft::{
    CHOP_FADE, CHOP_LOOP_PERIOD, CHOP_TILE_SIZE, FFT_FRAMES, FftWaterTextures,
    SWELL_FADE, SWELL_LOOP_PERIOD, SWELL_TILE_SIZE, fft_placeholder_image, spawn_fft_bake,
};
use crate::ocean::gpu_fft::FftCascade;
use crate::render::mesh::{
    CLIPMAP_BASE_STEP, CLIPMAP_RINGS, CLIPMAP_RING_CELLS, HOLE_AXES, HOLE_SHIFT, HOLE_VARIANTS,
    Sea, SeaRing, SeaRingHole, build_water_clipmap_ring, hole_variant,
};
use crate::simulation::{scalar_placeholder_image, terrain_sampler};

pub mod foam_trail;
pub mod hull_speed;
pub mod mesh;
pub mod prepass;
pub mod surface_prepass;
pub mod surface_wave;
pub mod splash;
pub mod swe;

pub const MAX_RIPPLES: usize = 32;
pub const MAX_SWELLS: usize = 4;
pub const MAX_WAKE_NODES: usize = MAX_WAKES * MAX_WAKE_NODES_PER_HEAD;
pub const MAX_WAKES: usize = 4;
pub const MAX_WAKE_NODES_PER_HEAD: usize = 48;
pub const MAX_WAKE_SURGES: usize = 12;
pub const MAX_FOAM_BODIES: usize = 4;
pub const MAX_OBSTACLE_VOLUMES: usize = 8;
pub const KELVIN_SLOPE: f32 = 0.354_1;
pub const SHOAL_DEPTH: f32 = 4.0;
pub const COAST_SHORE_ZONE: f32 = 6.0;
pub const COAST_LAP_DEPTH: f32 = 0.35;
pub const COAST_SLOPE_FLOOR: f32 = 0.08;
pub const COAST_SLOPE_CEILING: f32 = 1.0;
pub const COAST_WOBBLE: Vec2 = Vec2::new(0.31, 0.47);
pub const COAST_GRAVITY: f32 = 9.81;
pub const COAST_BREAK_DEPTH: f32 = 1.5;
pub const COAST_CREST_SKEW: f32 = 0.35;
pub const COAST_SHOAL_FLOOR: f32 = 0.05;
pub const COAST_BACKWASH_DEPTH: f32 = 1.2;
pub const COAST_BORE_SHARPNESS: f32 = 1.4;
pub const COAST_BACKWASH_GAIN: f32 = 0.35;
pub const COAST_BACKWASH_LAG: f32 = 0.6;
pub const COAST_RIB_FLOOR: f32 = 0.25;
pub const COAST_RUNUP_SLOPE_PEAK: f32 = 0.8;
pub const COAST_BACKWASH_FOAM_GAIN: f32 = 1.4;
pub const COAST_BORE_FRONT_GAIN: f32 = 1.0;
pub const COAST_BORE_FRONT_SHARP: f32 = 2.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct RippleWave {
    pub origin: Vec2,
    pub delta: Vec2,
    pub birth: f32,
    pub birth_span: f32,
    pub strength: f32,
    pub frequency: f32,
    pub speed: f32,
    pub decay: f32,
    pub spread: f32,
    pub radius: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct RippleSet {
    pub count: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    pub waves: [RippleWave; MAX_RIPPLES],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct WakeNode {
    pub position: Vec2,
    pub tangent: Vec2,
    pub birth: f32,
    pub speed: f32,
    pub arc: f32,
    pub beam: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct WakeHead {
    pub first: u32,
    pub count: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub beam: f32,
    pub length: f32,
    pub lifetime: f32,
    pub arm_slope: f32,
    pub width: f32,
    pub chop: f32,
    pub gain: f32,
    pub full_speed: f32,
    pub reach: f32,
    pub pad2: f32,
    pub pad3: f32,
    pub pad4: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct WakeSurge {
    pub position: Vec2,
    pub direction: Vec2,
    pub speed: f32,
    pub initial_speed: f32,
    pub age: f32,
    pub lifetime: f32,
    pub beam: f32,
    pub length: f32,
    pub gain: f32,
    pub full_speed: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
    pub pad3: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WakeSet {
    pub time: f32,
    pub surge_count: u32,
    pub pad1: f32,
    pub pad2: f32,
    pub heads: [WakeHead; MAX_WAKES],
    pub nodes: [WakeNode; MAX_WAKE_NODES],
    pub surges: [WakeSurge; MAX_WAKE_SURGES],
}

impl Default for WakeSet {
    fn default() -> Self {
        Self {
            time: 0.0,
            surge_count: 0,
            pad1: 0.0,
            pad2: 0.0,
            heads: [WakeHead::default(); MAX_WAKES],
            nodes: [WakeNode::default(); MAX_WAKE_NODES],
            surges: [WakeSurge::default(); MAX_WAKE_SURGES],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterOptics {
    pub scattering: Vec3,
    pub absorption: Vec3,
    pub sun_direction: Vec3,
    pub sun_illuminance: Vec3,
    pub ambient_illuminance: Vec3,
    pub sky_zenith: Vec3,
    pub sky_horizon: Vec3,
    pub max_depth: f32,
    pub phase_g: f32,
    pub pad0: f32,
}

impl Default for WaterOptics {
    fn default() -> Self {
        Self {
            scattering: Vec3::new(0.024, 0.042, 0.05),
            absorption: Vec3::new(0.09, 0.034, 0.021),
            sun_direction: Vec3::new(0.707, 0.0, 0.707),
            sun_illuminance: Vec3::splat(4.0),
            ambient_illuminance: Vec3::new(0.3, 0.38, 0.45),
            sky_zenith: Vec3::new(0.04, 0.15, 0.6),
            sky_horizon: Vec3::new(0.48, 0.6, 0.79),
            max_depth: 40.0,
            phase_g: 0.6,
            pad0: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterParams {
    pub time: f32,
    pub water_height: f32,
    pub foam_width: f32,
    pub foam_strength: f32,
    pub ripple_normal: f32,
    pub ripple_foam: f32,
    pub wave_energy: f32,
    pub refraction: f32,
    pub optics: WaterOptics,
    pub clipmap_base_step: f32,
    pub reflection_sphere_on: f32,
    pub ocean_body: f32,
    pub ssr_steps: f32,
    pub body_id: f32,
    pub body_level: f32,
    pub reflection_sphere: Vec4,
}

impl Default for WaterParams {
    fn default() -> Self {
        Self {
            time: 0.0,
            water_height: 0.0,
            foam_width: 0.8,
            foam_strength: 0.55,
            ripple_normal: 0.55,
            ripple_foam: 0.9,
            wave_energy: 0.35,
            refraction: 0.35,
            optics: WaterOptics::default(),
            clipmap_base_step: 0.0,
            reflection_sphere_on: 0.0,
            ocean_body: 0.0,
            ssr_steps: 16.0,
            body_id: 0.0,
            body_level: 0.0,
            reflection_sphere: Vec4::ZERO,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterDetail {
    pub drift: Vec2,
    pub detail_scale: f32,
    pub flow_scale: f32,
    pub flow_speed: f32,
    pub flow_strength: f32,
    pub layer_ratio: f32,
    pub gradient_step: f32,
    pub blend_a: f32,
    pub blend_b: f32,
    pub normal_gain: f32,
    pub foam_gain: f32,
    pub lean_gain: f32,
}

impl Default for WaterDetail {
    fn default() -> Self {
        Self {
            drift: Vec2::new(0.05, 0.04),
            detail_scale: 0.6,
            flow_scale: 0.25,
            flow_speed: 0.06,
            flow_strength: 0.15,
            layer_ratio: 2.7,
            gradient_step: 0.25,
            blend_a: 0.75,
            blend_b: 0.25,
            normal_gain: 0.22,
            foam_gain: 0.6,
            lean_gain: 0.5,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterDye {
    pub shallow: Vec3,
    pub deep: Vec3,
    pub beers_law: f32,
    pub depth_offset: f32,
    pub tint_exponent: f32,
    pub pad0: f32,
}

impl Default for WaterDye {
    fn default() -> Self {
        Self {
            shallow: Vec3::new(0.36, 0.83, 0.77),
            deep: Vec3::new(0.03, 0.26, 0.38),
            beers_law: 0.35,
            depth_offset: 0.0,
            tint_exponent: 1.5,
            pad0: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterCoast {
    pub swash_amplitude: f32,
    pub swash_speed: f32,
    pub swash_wavelength: f32,
    pub swash_reach: f32,
    pub feather_depth: f32,
    pub foam_bands: f32,
    pub lap_scale: f32,
    pub pad0: f32,
    pub swell_dir: Vec2,
}

impl Default for WaterCoast {
    fn default() -> Self {
        Self {
            swash_amplitude: 0.15,
            swash_speed: 1.6,
            swash_wavelength: 7.0,
            swash_reach: 0.2,
            feather_depth: 0.6,
            foam_bands: 0.8,
            lap_scale: 0.18,
            pad0: 0.0,
            swell_dir: Vec2::Y,
        }
    }
}

impl WaterCoast {
    pub fn reach(&self) -> f32 {
        self.swash_reach.max(0.05)
    }

    pub fn wavelength(&self) -> f32 {
        self.swash_wavelength.max(0.5)
    }

    pub fn cutoff_depth(&self) -> f32 {
        self.wavelength() / TAU
    }

    pub fn wavenumber0(&self) -> f32 {
        TAU / self.wavelength()
    }

    pub fn omega(&self) -> f32 {
        self.wavenumber0() * self.swash_speed.max(0.01)
    }

    pub fn phase_speed(&self, depth: f32) -> f32 {
        (COAST_GRAVITY * depth.clamp(0.0, self.cutoff_depth())).sqrt()
    }

    pub fn wavenumber(&self, depth: f32) -> f32 {
        let shoaled = depth.clamp(0.0, self.cutoff_depth());
        self.wavenumber0() * (self.cutoff_depth() / shoaled.max(COAST_SHOAL_FLOOR)).sqrt()
    }

    pub fn shoal_phase(&self, depth: f32, slope: f32) -> f32 {
        let cutoff = self.cutoff_depth();
        let shoaled = depth.clamp(0.0, cutoff);
        let deep = (depth - cutoff).max(0.0);
        self.wavenumber0() * (2.0 * (cutoff * shoaled).sqrt() + deep) / slope
    }

    pub fn break_skew(&self, rest_depth: f32) -> f32 {
        COAST_CREST_SKEW * (1.0 - smoothstep(0.0, COAST_BREAK_DEPTH, rest_depth))
    }

    pub fn crest(&self, phase: f32, skew: f32) -> f32 {
        phase.sin() + skew * (2.0 * phase).sin()
    }

    pub fn crest_slope(&self, phase: f32, skew: f32) -> f32 {
        phase.cos() + 2.0 * skew * (2.0 * phase).cos()
    }

    pub fn backwash_gate(&self, rest_depth: f32) -> f32 {
        1.0 - smoothstep(0.0, COAST_BACKWASH_DEPTH, rest_depth)
    }

    pub fn bore(&self, phase: f32) -> f32 {
        phase.sin().max(0.0).powf(COAST_BORE_SHARPNESS)
    }

    pub fn bore_slope(&self, phase: f32) -> f32 {
        let rising = phase.sin().max(0.0);
        COAST_BORE_SHARPNESS * rising.powf(COAST_BORE_SHARPNESS - 1.0) * phase.cos()
    }

    pub fn drawdown(&self, phase: f32) -> f32 {
        -COAST_BACKWASH_GAIN * (phase - COAST_BACKWASH_LAG).sin()
    }

    pub fn drawdown_slope(&self, phase: f32) -> f32 {
        -COAST_BACKWASH_GAIN * (phase - COAST_BACKWASH_LAG).cos()
    }

    pub fn runup(&self, phase: f32, skew: f32, gate: f32) -> f32 {
        let lap = self.crest(phase, skew);
        lerp(lap, self.bore(phase) + self.drawdown(phase), gate)
    }

    pub fn runup_slope(&self, phase: f32, skew: f32, gate: f32) -> f32 {
        let lap = self.crest_slope(phase, skew);
        lerp(lap, self.bore_slope(phase) + self.drawdown_slope(phase), gate)
    }

    pub fn backwash_foam(&self, phase: f32, skew: f32, gate: f32, band: f32, rib: f32) -> f32 {
        let rate = self.runup_slope(phase, skew, gate) / COAST_RUNUP_SLOPE_PEAK;
        let draining = (-rate).max(0.0).powf(1.5);
        let bore_front = rate.max(0.0).powf(COAST_BORE_FRONT_SHARP);
        let ribs = lerp(COAST_RIB_FLOOR, 1.0, rib);
        let foam = draining * COAST_BACKWASH_FOAM_GAIN * ribs + bore_front * COAST_BORE_FRONT_GAIN;
        (foam * band * gate * self.foam_bands).clamp(0.0, 1.0)
    }

    pub fn vert_damp(&self, rest_depth: f32) -> f32 {
        let deep = smoothstep(0.0, SHOAL_DEPTH, rest_depth);
        let shallow = lerp(self.lap_scale, 1.0, deep);
        shallow * smoothstep(-self.reach(), COAST_LAP_DEPTH, rest_depth)
    }

    pub fn lap_band(&self, rest_depth: f32) -> f32 {
        let in_land = smoothstep(-self.reach(), 0.0, rest_depth);
        let off_sea = 1.0 - smoothstep(COAST_LAP_DEPTH, COAST_SHORE_ZONE, rest_depth);
        in_land * off_sea
    }

    pub fn swash_at(&self, rest_depth: f32, phase: f32) -> f32 {
        let skew = self.break_skew(rest_depth);
        let gate = self.backwash_gate(rest_depth);
        self.swash_amplitude * self.lap_band(rest_depth) * self.runup(phase, skew, gate)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterCaustics {
    pub strength: f32,
    pub scale: f32,
    pub speed: f32,
    pub sharpness: f32,
}

impl Default for WaterCaustics {
    fn default() -> Self {
        Self {
            strength: 0.45,
            scale: 0.9,
            speed: 0.5,
            sharpness: 6.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct FftWaterParams {
    pub swell_tile_size: f32,
    pub swell_period: f32,
    pub swell_strength: f32,
    pub swell_fade_start: f32,
    pub swell_fade_end: f32,
    pub chop_tile_size: f32,
    pub chop_period: f32,
    pub chop_strength: f32,
    pub chop_fade_start: f32,
    pub chop_fade_end: f32,
    pub cap_tile_size: f32,
    pub cap_period: f32,
    pub cap_strength: f32,
    pub cap_fade_start: f32,
    pub cap_fade_end: f32,
    pub whitecap_threshold: f32,
    pub whitecap_gain: f32,
    pub frames: u32,
    pub pad0: u32,
    pub pad1: u32,
}

impl Default for FftWaterParams {
    fn default() -> Self {
        Self {
            swell_tile_size: SWELL_TILE_SIZE,
            swell_period: SWELL_LOOP_PERIOD,
            swell_strength: 0.5,
            swell_fade_start: SWELL_FADE.0,
            swell_fade_end: SWELL_FADE.1,
            chop_tile_size: CHOP_TILE_SIZE,
            chop_period: CHOP_LOOP_PERIOD,
            chop_strength: 0.7,
            chop_fade_start: CHOP_FADE.0,
            chop_fade_end: CHOP_FADE.1,
            cap_tile_size: crate::ocean::gpu_fft::FftCascade::CAPILLARY.tile_size,
            cap_period: 1.0,
            cap_strength: 0.35,
            cap_fade_start: crate::ocean::gpu_fft::FftCascade::CAPILLARY.fade_start,
            cap_fade_end: crate::ocean::gpu_fft::FftCascade::CAPILLARY.fade_end,
            whitecap_threshold: 0.45,
            whitecap_gain: 1.0,
            frames: FFT_FRAMES,
            pad0: 0,
            pad1: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct SwellWave {
    pub direction: Vec2,
    pub amplitude: f32,
    pub wavelength: f32,
    pub speed: f32,
    pub steepness: f32,
    pub pad0: f32,
    pub pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct SwellSet {
    pub count: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    pub waves: [SwellWave; MAX_SWELLS],
}

impl SwellSet {
    pub fn dominant_direction(&self) -> Vec2 {
        let mut heading = Vec2::ZERO;
        for wave in self.waves.iter().take(self.count as usize) {
            heading += wave.direction * wave.amplitude;
        }
        if heading.length_squared() < 1.0e-8 {
            return Vec2::Y;
        }
        heading.normalize()
    }

    pub fn amplitude_span(&self) -> f32 {
        self.waves
            .iter()
            .take(self.count as usize)
            .map(|wave| wave.amplitude)
            .sum()
    }

    pub fn offset_at(&self, x: f32, z: f32, time: f32, edge_len: f32) -> Vec3 {
        let point = Vec2::new(x, z);
        let mut offset = Vec3::ZERO;
        for wave in self.waves.iter().take(self.count as usize) {
            let phase = (TAU / wave.wavelength) * (wave.direction.dot(point) - wave.speed * time);
            let (s, c) = phase.sin_cos();
            let amplitude = wave.amplitude * nyquist_wave_damp(wave.wavelength, edge_len);
            let horizontal = wave.steepness * amplitude * c;
            offset += Vec3::new(
                wave.direction.x * horizontal,
                amplitude * s,
                wave.direction.y * horizontal,
            );
        }
        offset
    }

    pub fn height_at(&self, x: f32, z: f32, time: f32, edge_len: f32) -> f32 {
        gerstner_height(|x, z| self.offset_at(x, z, time, edge_len), x, z)
    }
}

pub(crate) fn gerstner_height(
    offset_at: impl Fn(f32, f32) -> Vec3,
    x: f32,
    z: f32,
) -> f32 {
    let drift = offset_at(x, z);
    offset_at(x - drift.x, z - drift.z).y
}

pub fn shore_vert_damp(rest_depth: f32) -> f32 {
    smoothstep(0.0, SHOAL_DEPTH, rest_depth)
}

pub fn nyquist_wave_damp(wavelength: f32, edge_len: f32) -> f32 {
    if edge_len <= 0.0 {
        return 1.0;
    }
    smoothstep(2.0 * edge_len, 4.0 * edge_len, wavelength)
}

pub const FFT_VERTEX_TEXEL_STEPS: f32 = 2.0;

pub fn clipmap_edge_length(base_step: f32, world: Vec2, viewer: Vec2) -> f32 {
    if base_step <= 0.0 {
        return 0.0;
    }
    let footprint = (world - viewer).abs().max_element();
    (footprint / (CLIPMAP_RING_CELLS / 2) as f32).max(base_step)
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct WaterMaterialKey {
    pub foam: bool,
    pub optics: bool,
    pub ripples: bool,
    pub body_foam: bool,
    pub obstacle_foam: bool,
    pub detail: bool,
    pub dye: bool,
    pub caustics: bool,
    pub refract: bool,
    pub fft: bool,
    pub coast: bool,
    pub override_shader: Option<Uuid>,
}

impl From<&WaterMaterialExt> for WaterMaterialKey {
    fn from(ext: &WaterMaterialExt) -> Self {
        Self {
            foam: ext.foam,
            optics: ext.optics,
            ripples: ext.ripples,
            body_foam: ext.body_foam,
            obstacle_foam: ext.obstacle_foam,
            detail: ext.detail,
            dye: ext.dye,
            caustics: ext.caustics,
            refract: ext.refract,
            fft: ext.fft,
            coast: ext.coast,
            override_shader: ext.override_shader.as_ref().and_then(shader_override_uuid),
        }
    }
}

pub fn water_shader_defs(key: &WaterMaterialKey) -> Vec<ShaderDefVal> {
    vec![
        ShaderDefVal::Bool("WATER_FOAM".into(), key.foam),
        ShaderDefVal::Bool("WATER_OPTICS".into(), key.optics),
        ShaderDefVal::Bool("WATER_RIPPLES".into(), key.ripples),
        ShaderDefVal::Bool("WATER_BODY_FOAM".into(), key.body_foam),
        ShaderDefVal::Bool("WATER_OBSTACLE_FOAM".into(), key.obstacle_foam),
        ShaderDefVal::Bool("WATER_DETAIL".into(), key.detail),
        ShaderDefVal::Bool("WATER_DYE".into(), key.dye),
        ShaderDefVal::Bool("WATER_CAUSTICS".into(), key.caustics),
        ShaderDefVal::Bool("WATER_REFRACT".into(), key.refract),
        ShaderDefVal::Bool("WATER_FFT".into(), key.fft),
        ShaderDefVal::Bool("WATER_COAST".into(), key.coast),
    ]
}

pub const SURFACE_PREPASS_SHADER: &str =
    "embedded://world_water/shaders/water/surface_prepass.wesl";

pub fn apply_water_specialization(descriptor: &mut RenderPipelineDescriptor, key: &WaterMaterialKey) {
    descriptor.vertex.shader_defs.extend(water_shader_defs(key));
    if let Some(fragment) = descriptor.fragment.as_mut() {
        fragment.shader_defs.extend(water_shader_defs(key));
        if let Some(uuid) = key.override_shader {
            fragment.shader = Handle::from(uuid);
        }
    }
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
#[bind_group_data(WaterMaterialKey)]
pub struct WaterMaterialExt {
    #[uniform(100)]
    pub params: WaterParams,
    #[uniform(101)]
    pub waves: RippleSet,
    #[uniform(102)]
    pub swells: SwellSet,
    #[uniform(103)]
    pub body_volumes: [SdfVolume; MAX_FOAM_BODIES],
    #[texture(104, dimension = "3d", sample_type = "float", filterable = false)]
    pub body_sdf: Handle<Image>,
    #[uniform(137)]
    pub obstacle_volumes: [SdfVolume; MAX_OBSTACLE_VOLUMES],
    #[texture(138, dimension = "3d", sample_type = "float", filterable = false)]
    pub obstacle_sdf: Handle<Image>,
    #[uniform(105)]
    pub detail_settings: WaterDetail,
    #[uniform(106)]
    pub dye_settings: WaterDye,
    #[uniform(107)]
    pub caustics_settings: WaterCaustics,
    #[uniform(108)]
    pub fft_params: FftWaterParams,
    #[texture(109, dimension = "2d_array")]
    #[sampler(113)]
    pub swell_displacement: Handle<Image>,
    #[texture(110, dimension = "2d_array")]
    pub swell_derivatives: Handle<Image>,
    #[texture(111, dimension = "2d_array")]
    pub chop_displacement: Handle<Image>,
    #[texture(112, dimension = "2d_array")]
    pub chop_derivatives: Handle<Image>,
    #[texture(134, dimension = "2d_array")]
    pub cap_derivatives: Handle<Image>,
    #[uniform(114)]
    pub terrain_field: WorldField,
    #[texture(115, sample_type = "float", filterable = false)]
    pub terrain_height: Handle<Image>,
    #[uniform(117)]
    pub flood_field: WorldField,
    #[texture(116, sample_type = "float", filterable = false)]
    pub flood_depth: Handle<Image>,
    #[uniform(118)]
    pub dynamic_params: DynamicParamBuffer,
    #[uniform(119)]
    pub wakes: WakeSet,
    #[uniform(120)]
    pub coast_settings: WaterCoast,
    #[texture(121, sample_type = "float", filterable = false)]
    pub surface_wave: Handle<Image>,
    #[uniform(122)]
    pub surface_wave_field: surface_wave::SurfaceWaveUniform,
    #[texture(123, sample_type = "float", filterable = false)]
    pub foam_advected: Handle<Image>,
    #[uniform(124)]
    pub foam_advected_field: surface_wave::SurfaceWaveUniform,
    #[texture(125, sample_type = "float", filterable = false)]
    pub swe_depth: Handle<Image>,
    #[texture(126, sample_type = "float", filterable = false)]
    pub swe_foam: Handle<Image>,
    #[uniform(127)]
    pub swe_field: swe::SweFieldUniform,
    #[uniform(128)]
    pub vt_frame: VtFrameParams,
    #[texture(129, sample_type = "float", filterable = false)]
    pub vt_table: Handle<Image>,
    #[texture(130, sample_type = "float", filterable = false)]
    pub vt_height_pool: Handle<Image>,
    #[texture(131, sample_type = "float", filterable = false)]
    pub vt_flow_pool: Handle<Image>,
    #[texture(132, sample_type = "float", filterable = false)]
    pub vt_distance_pool: Handle<Image>,
    #[texture(133, sample_type = "float", filterable = false)]
    pub vt_material_pool: Handle<Image>,
    #[storage(136, read_only)]
    pub body_materials: Handle<ShaderBuffer>,
    pub foam: bool,
    pub optics: bool,
    pub ripples: bool,
    pub body_foam: bool,
    pub obstacle_foam: bool,
    pub detail: bool,
    pub dye: bool,
    pub caustics: bool,
    pub refract: bool,
    pub fft: bool,
    pub coast: bool,
    pub override_shader: Option<Handle<Shader>>,
}

impl Default for WaterMaterialExt {
    fn default() -> Self {
        Self {
            params: default(),
            waves: default(),
            swells: default(),
            body_volumes: [SdfVolume::default(); MAX_FOAM_BODIES],
            body_sdf: default(),
            obstacle_volumes: [SdfVolume::default(); MAX_OBSTACLE_VOLUMES],
            obstacle_sdf: default(),
            detail_settings: default(),
            dye_settings: default(),
            caustics_settings: default(),
            fft_params: default(),
            swell_displacement: default(),
            swell_derivatives: default(),
            chop_displacement: default(),
            chop_derivatives: default(),
            cap_derivatives: default(),
            terrain_field: default(),
            terrain_height: default(),
            flood_field: default(),
            flood_depth: default(),
            dynamic_params: default(),
            wakes: default(),
            coast_settings: default(),
            surface_wave: default(),
            surface_wave_field: default(),
            foam_advected: default(),
            foam_advected_field: default(),
            swe_depth: default(),
            swe_foam: default(),
            swe_field: default(),
            vt_frame: default(),
            vt_table: default(),
            vt_height_pool: default(),
            vt_flow_pool: default(),
            vt_distance_pool: default(),
            vt_material_pool: default(),
            body_materials: default(),
            foam: true,
            optics: true,
            ripples: true,
            body_foam: false,
            obstacle_foam: false,
            detail: true,
            dye: true,
            caustics: true,
            refract: true,
            fft: false,
            coast: true,
            override_shader: None,
        }
    }
}

impl WaterMaterialExt {
    pub fn share_sea_state_from(&mut self, sea: &Self) {
        let Self {
            params,
            waves,
            swells,
            detail_settings,
            dye_settings,
            caustics_settings,
            fft_params,
            swell_displacement,
            swell_derivatives,
            chop_displacement,
            chop_derivatives,
            cap_derivatives,
            terrain_field,
            terrain_height,
            flood_field,
            flood_depth,
            wakes,
            coast_settings,
            surface_wave,
            surface_wave_field,
            foam_advected,
            foam_advected_field,
            swe_depth,
            swe_foam,
            swe_field,
            foam,
            optics,
            ripples,
            body_foam,
            obstacle_foam,
            obstacle_volumes,
            obstacle_sdf,
            detail,
            dye,
            caustics,
            refract,
            fft,
            coast,
            ..
        } = self;
        *params = WaterParams {
            water_height: params.water_height,
            clipmap_base_step: params.clipmap_base_step,
            ocean_body: params.ocean_body,
            reflection_sphere: params.reflection_sphere,
            reflection_sphere_on: params.reflection_sphere_on,
            ..sea.params
        };
        *waves = sea.waves;
        *swells = sea.swells;
        *detail_settings = sea.detail_settings;
        *dye_settings = sea.dye_settings;
        *caustics_settings = sea.caustics_settings;
        *fft_params = sea.fft_params;
        *swell_displacement = sea.swell_displacement.clone();
        *swell_derivatives = sea.swell_derivatives.clone();
        *chop_displacement = sea.chop_displacement.clone();
        *chop_derivatives = sea.chop_derivatives.clone();
        *cap_derivatives = sea.cap_derivatives.clone();
        *terrain_field = sea.terrain_field;
        *terrain_height = sea.terrain_height.clone();
        *flood_field = sea.flood_field;
        *flood_depth = sea.flood_depth.clone();
        *wakes = sea.wakes;
        *coast_settings = sea.coast_settings;
        *surface_wave = sea.surface_wave.clone();
        *surface_wave_field = sea.surface_wave_field;
        *foam_advected = sea.foam_advected.clone();
        *foam_advected_field = sea.foam_advected_field;
        *swe_depth = sea.swe_depth.clone();
        *swe_foam = sea.swe_foam.clone();
        *swe_field = sea.swe_field;
        *foam = sea.foam;
        *optics = sea.optics;
        *ripples = sea.ripples;
        *body_foam = sea.body_foam;
        *obstacle_foam = sea.obstacle_foam;
        *obstacle_volumes = sea.obstacle_volumes;
        *obstacle_sdf = sea.obstacle_sdf.clone();
        *detail = sea.detail;
        *dye = sea.dye;
        *caustics = sea.caustics;
        *refract = sea.refract;
        *fft = sea.fft;
        *coast = sea.coast;
    }
}

impl MaterialExtension for WaterMaterialExt {
    fn vertex_shader() -> ShaderRef {
        "embedded://world_water/shaders/water/water_vertex.wesl".into()
    }

    fn fragment_shader() -> ShaderRef {
        "embedded://world_water/shaders/water/water.wesl".into()
    }

    fn deferred_fragment_shader() -> ShaderRef {
        "embedded://world_water/shaders/water/water.wesl".into()
    }

    fn enable_prepass() -> bool {
        false
    }

    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        apply_water_specialization(descriptor, &key.bind_group_data);
        Ok(())
    }
}

pub type WaterMaterial = ExtendedMaterial<StandardMaterial, WaterMaterialExt>;

impl bevy_shader_kit::OverrideTarget for WaterMaterialExt {
    fn set_override_shader(&mut self, handle: Handle<Shader>) {
        self.override_shader = Some(handle);
    }
}

impl bevy_shader_kit::DynamicParamExtension for WaterMaterialExt {
    fn dynamic_params_mut(&mut self) -> &mut DynamicParamBuffer {
        &mut self.dynamic_params
    }

    fn override_shader(&self) -> Option<&Handle<Shader>> {
        self.override_shader.as_ref()
    }
}

#[derive(Resource)]
pub struct WaterSurface {
    pub material: Handle<WaterMaterial>,
    pub ring_materials: Vec<Handle<WaterMaterial>>,
}

impl WaterSurface {
    pub fn all(&self) -> impl Iterator<Item = &Handle<WaterMaterial>> {
        std::iter::once(&self.material).chain(self.ring_materials.iter())
    }
}

const EMPTY_SDF: f32 = 1.0e6;
const WHITECAP_BASE: f32 = 0.2;
const WHITECAP_ENERGY: f32 = 0.6;
const CAP_STRENGTH_SHARE: f32 = 0.4;
const LIVE_FFT_PERIOD: f32 = 1.0;

pub const MENISCUS_BAND_SCALE: f32 = 0.1;
pub const MIN_MENISCUS_BAND: f32 = 1e-4;

#[repr(C)]
#[derive(Component, ExtractComponent, Clone, Copy, Debug, ShaderType, Reflect)]
#[extract_app(RenderApp)]
pub struct UnderwaterPostProcess {
    pub optics: WaterOptics,
    pub swells: SwellSet,
    pub water_height: f32,
    pub time: f32,
    pub meniscus_thickness: f32,
    pub distortion_strength: f32,
    pub enabled: u32,
    pub fft_swell_height: f32,
    pub fft_on: f32,
    pub fft_swell_slope: Vec2,
    pub shaft_gain: f32,
    pub shaft_anisotropy: f32,
    pub shaft_range: f32,
    pub meniscus_color: Vec3,
    pub eye_sub: f32,
    pub terrain_field: WorldField,
    pub wet_lens: f32,
    pub shaft_steps: f32,
}

impl Default for UnderwaterPostProcess {
    fn default() -> Self {
        Self {
            optics: WaterOptics::default(),
            swells: SwellSet::default(),
            water_height: 0.0,
            time: 0.0,
            meniscus_thickness: 0.06,
            distortion_strength: 0.02,
            enabled: 0,
            fft_swell_height: 0.0,
            fft_on: 0.0,
            fft_swell_slope: Vec2::ZERO,
            shaft_gain: 0.5,
            shaft_anisotropy: 4.0,
            shaft_range: 12.0,
            meniscus_color: Vec3::new(0.55, 0.75, 0.72),
            eye_sub: 0.0,
            terrain_field: WorldField::default(),
            wet_lens: 0.0,
            shaft_steps: 16.0,
        }
    }
}

impl UnderwaterPostProcess {
    pub fn meniscus_band(&self) -> f32 {
        (self.meniscus_thickness * MENISCUS_BAND_SCALE).max(MIN_MENISCUS_BAND)
    }
}

impl PostProcessEffect for UnderwaterPostProcess {
    fn fragment_shader() -> ShaderRef {
        "embedded://world_water/shaders/post_process/underwater.wesl".into()
    }

    fn is_enabled(&self) -> bool {
        self.enabled != 0 || self.wet_lens > 0.0
    }

    fn extra_layout() -> Option<BindGroupLayoutDescriptor> {
        Some(surface_prepass::water_prepass_extra_layout())
    }
}



const WATER_SHADER_SOURCE: &str = include_str!("../shaders/water/water.wesl");

const WATER_SLOTS: [ShaderSlot; 13] = [
    ShaderSlot {
        hook: ShaderHook::SurfaceDetail,
        default: "    @if(WATER_DETAIL) {\n        let focal_px = view.viewport.w * 0.5 * view.clip_from_world[1][1];\n        let footprint = detail_footprint(ctx.p, pbr_input.N, view.world_position, focal_px);\n        let field = detail_field(ctx.p.xz, water.time, footprint, vt_bound_flow(ctx.p.xz));\n        ctx.detail = field.slope;\n        ctx.slope = ctx.detail * detail.normal_gain;\n        lean_cov = field.cov;\n    }\n    @if(WATER_FFT) {\n        let fft_s = fft_surface(ctx.p.xz, water.time);\n        ctx.detail = ctx.detail * fft_s.w;\n        ctx.slope = ctx.slope + fft_s.xy * body_material.waves.fft;\n        ctx.fft_foam = fft_s.z * body_material.waves.fft;\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::RippleField,
        default: "    @if(WATER_RIPPLES) {\n        ctx.ripple = ripple_slope(ctx.p.xz, water.time);\n        ctx.slope = ctx.slope + ctx.ripple * water.ripple_normal;\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::DepthSample,
        default: "        let surface_view_z = depth_ndc_to_view_z(in.position.z);\n        var probe = in.position;\n        @if(WATER_REFRACT) {\n            var refraction_strength: f32 = water.refraction * edge_fade;\n            @if(WATER_COAST) {\n                refraction_strength = refraction_strength * smoothstep(0.0, coast_feather, geo_depth);\n            }\n            let disp = refracted_uv(ctx.slope, refraction_strength, surface_view_z);\n            bed_disp = uv_offset(disp);\n            probe = refracted_probe(in.position, disp);\n        }\n        var bed_ndc = prepass_depth(probe, 0u);\n        var behind_view_z = depth_ndc_to_view_z(bed_ndc);\n        if (surface_view_z < behind_view_z) {\n            probe = in.position;\n            bed_disp = vec2<f32>(0.0);\n            bed_ndc = prepass_depth(in.position, 0u);\n            behind_view_z = depth_ndc_to_view_z(bed_ndc);\n        }\n        if (bed_ndc <= 1.0e-5) {\n            bed_world = ctx.p + normalize(ctx.p - view.world_position) * water.optics.max_depth;\n        } else {\n            bed_world = bed_world_position(probe, bed_ndc);\n        }\n        optical_depth = clamp(distance(ctx.p, bed_world), 0.0, water.optics.max_depth);\n        vertical_depth = clamp(min(ctx.p.y - bed_world.y, geo_depth), 0.0, water.optics.max_depth);\n        ctx.depth = select(max(-surface_view_z, 0.0), optical_depth, front);\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::BodyDye,
        default: "    @if(WATER_DYE || WATER_CAUSTICS) {\n        ctx.blend = depth_blend(ctx.depth);\n    }\n    @if(WATER_DYE) {\n        if (front) {\n            ctx.tint = depth_tint(ctx.blend);\n            dye_veil = mix(vec3<f32>(1.0), transmitted_tint(ctx.blend, ctx.tint), edge_fade);\n        }\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamEdge,
        default: "        var shore_edge = shore_edge_mask(vertical_depth, water.foam_width);\n        @if(WATER_COAST) {\n            shore_edge = shore_edge * shore_foam_lip(vertical_depth);\n        }\n        ctx.edge = max(shore_edge, ripple_foam_edge(length(ctx.ripple), water.ripple_foam));\n        @if(WATER_FFT) {\n            ctx.edge = max(ctx.edge, ctx.fft_foam);\n        }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamPattern,
        default: "        ctx.pattern = foam_web(ctx.p.xz, water.time);\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamRoughness,
        default: "            pbr_input.material.perceptual_roughness = apply_foam_roughness(pbr_input.material.perceptual_roughness, ctx.foam);\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::Caustics,
        default: "    @if(WATER_CAUSTICS) {\n        if (front) {\n            caustic_veil = seabed_caustics(bed_world.xz, vertical_depth, optical_depth, seabed, water.time, water.optics);\n        }\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::PreLighting,
        default: "",
        locator: Some("    out.color = apply_pbr_lighting(pbr_input);\n"),
    },
    ShaderSlot {
        hook: ShaderHook::VolumeOptics,
        default: "        if (front) {\n            let in_scatter = water_volume_in_scatter(pbr_input.V, pbr_input.N, optical_depth, water.optics);\n            under_term = under_term + in_scatter * edge_fade;\n        }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::PostLighting,
        default: "    if (front) {\n        let eye = reflection_eye(view.world_position, ctx.p, pbr_input.V, water_body_reflection_sphere(body_material, water.reflection_sphere), water_body_reflection_enabled(body_material, water.reflection_sphere_on));\n        let sky = sky_reflection(eye, pbr_input.N, water.optics);\n        var mirror = sky * WATER_SKY_GAIN;\n        let mirror_weight = sky_reflectance(pbr_input.N, pbr_input.V) * edge_fade * (1.0 - ctx.foam);\n        @if(DEPTH_PREPASS && VIEW_TRANSMISSION_TEXTURE) {\n            if (mirror_weight > WATER_MIRROR_SSR_FLOOR) {\n                let ssr = ssr_reflection(in.position, ctx.p, pbr_input.N, pbr_input.V, pbr_input.material.perceptual_roughness, water.ssr_steps);\n                mirror = mix(mirror, ssr.rgb, ssr.a);\n            }\n        }\n        out.color = vec4<f32>(out.color.rgb + mirror_weight * mirror + (1.0 - mirror_weight) * under_term, out.color.a);\n    }\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::FoamShade,
        default: "            out.color = vec4<f32>(blend_foam_color(out.color.rgb, foam_tint, ctx.foam), max(out.color.a, ctx.foam));\n",
        locator: None,
    },
    ShaderSlot {
        hook: ShaderHook::PostProcess,
        default: "",
        locator: Some("    return out;\n}\n"),
    },
];

pub fn water_blueprint() -> ShaderBlueprint {
    source_blueprint_in("water", WATER_SHADER_SOURCE, &WATER_SLOTS, "world_water")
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

pub(crate) fn setup_water_surface(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut water_materials: ResMut<Assets<WaterMaterial>>,
    sea_state: Res<SeaState>,
    quality: Res<WaterQualityConfig>,
) {
    let placeholder = images.add(fft_placeholder_image());
    let template = WaterMaterial {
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
                ocean_body: 1.0,
                ssr_steps: quality.ssr_steps as f32,
                ..default()
            },
            swells: sea_state.effective_swells(),
            detail_settings: sea_state.detail,
            dye_settings: sea_state.dye,
            caustics_settings: sea_state.caustics,
            body_sdf: empty_sdf_image(&mut images),
            obstacle_sdf: empty_sdf_image(&mut images),
            terrain_height: placeholder_terrain_image(&mut images),
            flood_depth: scalar_placeholder_image(&mut images, 1.0),
            surface_wave: scalar_placeholder_image(&mut images, 0.0),
            foam_advected: scalar_placeholder_image(&mut images, 0.0),
            swell_displacement: placeholder.clone(),
            swell_derivatives: placeholder.clone(),
            chop_displacement: placeholder.clone(),
            chop_derivatives: placeholder.clone(),
            cap_derivatives: placeholder.clone(),
            ..default()
        },
    };
    let mut material = template.clone();
    material.extension.params.clipmap_base_step = CLIPMAP_BASE_STEP;
    let sea_material = water_materials.add(material);
    commands.insert_resource(WaterSurface {
        material: sea_material.clone(),
        ring_materials: vec![],
    });
    commands.insert_resource(FftWaterTextures {
        ready: false,
        live: false,
        swell_displacement: placeholder.clone(),
        swell_derivatives: placeholder.clone(),
        chop_displacement: placeholder.clone(),
        chop_derivatives: placeholder.clone(),
        cap_derivatives: placeholder,
        ..default()
    });
    commands.insert_resource(spawn_fft_bake(!quality.fft_live));
    for ring in 0..CLIPMAP_RINGS {
        let base = (
            Name::new(format!("Sea Ring {ring}")),
            Sea,
            SeaRing(ring),
            Transform::from_xyz(0.0, sea_state.sea_level, 0.0),
            MeshMaterial3d(sea_material.clone()),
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

#[derive(Default)]
pub struct WaterPlaceholders {
    pub frame: VtFrameParams,
    pub vat: Handle<Image>,
    pub height_pool: Handle<Image>,
    pub flow_pool: Handle<Image>,
    pub distance_pool: Handle<Image>,
    pub material_pool: Handle<Image>,
    pub body_sdf: Handle<Image>,
    pub obstacle_sdf: Handle<Image>,
    pub swell_stack: Handle<Image>,
}

fn vt_placeholder_image(images: &mut Assets<Image>, format: TextureFormat) -> Handle<Image> {
    let channels = match format {
        TextureFormat::R32Float => 1,
        TextureFormat::Rg32Float => 2,
        _ => 4,
    };
    images.add(Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0u8; channels * 4],
        format,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    ))
}

pub fn create_water_placeholders(images: &mut Assets<Image>) -> WaterPlaceholders {
    WaterPlaceholders {
        frame: VtFrameParams {
            world_min: IVec2::ZERO,
            span: 1,
            tile_world_size: vt_tile_world_size(0),
            pad0: 0,
            lod1_world_size: vt_tile_world_size(1),
        },
        vat: vt_placeholder_image(images, TextureFormat::Rgba32Float),
        height_pool: vt_placeholder_image(images, TextureFormat::R32Float),
        flow_pool: vt_placeholder_image(images, TextureFormat::Rg32Float),
        distance_pool: vt_placeholder_image(images, TextureFormat::R32Float),
        material_pool: vt_placeholder_image(images, TextureFormat::Rg32Float),
        body_sdf: empty_sdf_image(images),
        obstacle_sdf: empty_sdf_image(images),
        swell_stack: images.add(fft_placeholder_image()),
    }
}

pub(crate) fn bind_water_placeholders(
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    mut placeholders: Local<Option<WaterPlaceholders>>,
) {
    let holder = placeholders.get_or_insert_with(|| create_water_placeholders(&mut images));
    for (_, material) in materials.iter_mut() {
        let extension = &mut material.extension;
        if extension.vt_table == Handle::default() {
            extension.vt_frame = holder.frame;
            extension.vt_table = holder.vat.clone();
            extension.vt_height_pool = holder.height_pool.clone();
            extension.vt_flow_pool = holder.flow_pool.clone();
            extension.vt_distance_pool = holder.distance_pool.clone();
            extension.vt_material_pool = holder.material_pool.clone();
        }
        if extension.body_sdf == Handle::default() {
            extension.body_sdf = holder.body_sdf.clone();
        }
        if extension.obstacle_sdf == Handle::default() {
            extension.obstacle_sdf = holder.obstacle_sdf.clone();
        }
        if extension.swell_displacement == Handle::default() {
            extension.swell_displacement = holder.swell_stack.clone();
            extension.swell_derivatives = holder.swell_stack.clone();
            extension.chop_displacement = holder.swell_stack.clone();
            extension.chop_derivatives = holder.swell_stack.clone();
            extension.cap_derivatives = holder.swell_stack.clone();
        }
    }
}

pub fn encode_water_body_materials(slots: &[WaterBodyMaterial]) -> Vec<u8> {
    let mut buffer = DynamicStorageBuffer::new_with_alignment(Vec::new(), 32);
    for slot in slots {
        buffer
            .write(slot)
            .expect("a body material table always encodes");
    }
    buffer.into_inner()
}

pub(crate) fn sync_water_body_materials(
    bodies: Option<Res<WaterBodies>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    mut table: Local<Option<(Handle<ShaderBuffer>, Vec<u8>)>>,
) {
    let slots = match bodies.as_deref() {
        Some(bodies) => bodies.material_slots(),
        None => vec![WaterBodyMaterial::default()],
    };
    let bytes = encode_water_body_materials(&slots);
    let handle = match table.as_mut() {
        Some((handle, cached)) => {
            if *cached != bytes {
                if let Some(mut buffer) = buffers.get_mut(&*handle) {
                    buffer.clear();
                    buffer.extend_from_slice(&bytes);
                }
                *cached = bytes;
            }
            handle.clone()
        }
        None => {
            let handle = buffers.add(ShaderBuffer::new(
                bytes.clone(),
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            ));
            *table = Some((handle.clone(), bytes));
            handle
        }
    };
    for (_, material) in materials.iter_mut() {
        if material.extension.body_materials != handle {
            material.extension.body_materials = handle.clone();
        }
    }
}

fn live_fft_params(base: FftWaterParams, cascades: &[FftCascade; 3]) -> FftWaterParams {
    let (swell, mid, cap) = (cascades[0], cascades[1], cascades[2]);
    FftWaterParams {
        swell_tile_size: swell.tile_size,
        swell_period: LIVE_FFT_PERIOD,
        swell_fade_start: swell.fade_start,
        swell_fade_end: swell.fade_end,
        chop_tile_size: mid.tile_size,
        chop_period: LIVE_FFT_PERIOD,
        chop_fade_start: mid.fade_start,
        chop_fade_end: mid.fade_end,
        cap_tile_size: cap.tile_size,
        cap_period: LIVE_FFT_PERIOD,
        cap_fade_start: cap.fade_start,
        cap_fade_end: cap.fade_end,
        frames: 1,
        ..base
    }
}

pub(crate) fn sync_water_params(
    time: Res<Time>,
    sea_state: Res<SeaState>,
    surface: Option<Res<WaterSurface>>,
    fft_textures: Option<Res<FftWaterTextures>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    let Some(surface) = surface else {
        return;
    };
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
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
        fft_params.cap_strength = chop_strength * CAP_STRENGTH_SHARE;
        fft_params.whitecap_gain =
            WHITECAP_BASE + WHITECAP_ENERGY * sea_state.effective_wave_energy();
        if let Some(textures) = &fft_textures {
            if textures.live {
                fft_params = live_fft_params(fft_params, &textures.cascades);
            }
        }
        material.extension.fft_params = fft_params;
        if let Some(textures) = &fft_textures {
            if textures.ready {
                material.extension.swell_displacement = textures.swell_displacement.clone();
                material.extension.swell_derivatives = textures.swell_derivatives.clone();
                material.extension.chop_displacement = textures.chop_displacement.clone();
                material.extension.chop_derivatives = textures.chop_derivatives.clone();
                material.extension.cap_derivatives = textures.cap_derivatives.clone();
            }
            material.extension.fft =
                textures.ready && sea_state.fft_enabled && sea_state.swells_enabled;
        }
    }
}

pub fn flip_material_flag(
    surface: Option<&WaterSurface>,
    materials: &mut Assets<WaterMaterial>,
    label: &str,
    mut flag: impl FnMut(&mut WaterMaterialExt) -> &mut bool,
) -> Option<String> {
    let surface = surface?;
    let mut flipped = None;
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let value = flag(&mut material.extension);
        *value = !*value;
        flipped = Some(*value);
    }
    flipped.map(|on| format!("{label}: {}", if on { "on" } else { "off" }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocean::drive_sea_level;
    use bevy::time::TimeUpdateStrategy;

    #[test]
    fn the_optics_shader_carries_the_sphere_correction() {
        let optics = include_str!("../shaders/water/optics.wesl");
        assert!(optics.contains("let sagitta = radius - sqrt(max(radius * radius - lateral * lateral, 0.0));"));
        assert!(optics.contains("return normalize(to_eye - up * sagitta);"));
        assert!(!optics.contains("sphere_corrected_eye"));
        let water = include_str!("../shaders/water/water.wesl");
        assert!(
            water.contains(
                "water_body_reflection_sphere(body_material, water.reflection_sphere)"
            ),
            "water.wesl must take the reflection sphere from the body material table"
        );
        assert!(
            water.contains("sky_reflection(eye, pbr_input.N, water.optics)"),
            "water.wesl must route the reflection through the sphere-corrected eye"
        );
    }

    fn key_ext() -> WaterMaterialExt {
        WaterMaterialExt {
            optics: false,
            ..default()
        }
    }

    #[test]
    fn key_mirrors_extension_flags() {
        let key = WaterMaterialKey::from(&key_ext());
        assert!(key.foam);
        assert!(!key.optics);
        assert!(key.ripples);
        assert!(!key.fft);
        assert_eq!(key.override_shader, None);
    }

    #[test]
    fn ripple_uniform_matches_the_shader_layout() {
        assert_eq!(RippleWave::min_size().get(), 48);
        assert_eq!(RippleSet::min_size().get(), 16 + 48 * MAX_RIPPLES as u64);
    }

    #[test]
    fn optics_uniform_matches_the_shader_layout() {
        assert_eq!(WaterOptics::min_size().get(), 128);
        let source = include_str!("../shaders/water/optics_types.wesl");
        for field in [
            "scattering",
            "absorption",
            "sun_direction",
            "sun_illuminance",
            "ambient_illuminance",
            "sky_zenith",
            "sky_horizon",
            "max_depth",
            "phase_g",
        ] {
            assert!(
                source.contains(&format!("{field}:")),
                "optics_types.wesl is missing the `{field}` field"
            );
        }
    }

    #[test]
    fn params_uniform_embeds_the_shared_optics() {
        assert_eq!(WaterParams::min_size().get(), 208);
        let source = include_str!("../shaders/water/types.wesl");
        assert!(source.contains("optics: WaterOptics,"));
    }

    #[test]
    fn the_body_material_table_strides_by_its_entry() {
        let mut slots = vec![WaterBodyMaterial::default(); 3];
        slots[2].waves.gerstner = 0.25;
        slots[2].reflection_sphere = Vec4::new(1.0, 2.0, 3.0, 4.0);
        let bytes = encode_water_body_materials(&slots);
        let stride = WaterBodyMaterial::min_size().get() as usize;
        assert_eq!(bytes.len(), stride * 3);
        let field = |slot: usize, index: usize| {
            let start = slot * stride + index * 4;
            f32::from_le_bytes(bytes[start..start + 4].try_into().unwrap())
        };
        assert_eq!(field(2, 0), 0.25, "the first field lands in its own slot");
        assert_eq!(
            field(2, stride / 4 - 1),
            4.0,
            "the reflection sphere's radius closes the entry"
        );
        assert_eq!(field(0, 0), 1.0, "an untouched slot keeps the ocean weights");
    }

    #[test]
    fn shader_declares_the_same_ripple_capacity() {
        let source = include_str!("../shaders/water/ripples.wesl");
        assert!(source.contains(&format!("array<RippleWave, {MAX_RIPPLES}>")));
        assert!(source.contains(&format!("min(ripples.count, {MAX_RIPPLES}u)")));
        assert!(source.contains("@binding(101)"));
    }

    #[test]
    fn wake_uniform_matches_the_shader_layout() {
        assert_eq!(WakeNode::min_size().get(), 32);
        assert_eq!(WakeHead::min_size().get(), 64);
        assert_eq!(WakeSurge::min_size().get(), 64);
        assert_eq!(
            WakeSet::min_size().get(),
            16 + 64 * MAX_WAKES as u64
                + 32 * MAX_WAKE_NODES as u64
                + 64 * MAX_WAKE_SURGES as u64
        );
        let source = include_str!("../shaders/water/wake.wesl");
        assert!(source.contains(&format!("array<WakeNode, {MAX_WAKE_NODES}>")));
        assert!(source.contains(&format!("array<WakeHead, {MAX_WAKES}>")));
        assert!(source.contains(&format!("array<WakeSurge, {MAX_WAKE_SURGES}>")));
        assert!(source.contains(&format!("const WAKE_HEADS: u32 = {MAX_WAKES}u;")));
        assert!(source
            .contains(&format!("const WAKE_NODES_PER_HEAD: u32 = {MAX_WAKE_NODES_PER_HEAD}u;")));
        assert!(source.contains(&format!("const WAKE_SURGES: u32 = {MAX_WAKE_SURGES}u;")));
        assert!(source.contains(&format!("const WAKE_KELVIN_SLOPE: f32 = {KELVIN_SLOPE};")));
        assert!(source.contains("@binding(119)"));
    }

    #[test]
    fn uniform_arrays_use_a_legal_stride() {
        let strides = [
            ("WakeNode", WakeNode::min_size().get()),
            ("WakeHead", WakeHead::min_size().get()),
            ("WakeSurge", WakeSurge::min_size().get()),
            ("RippleWave", RippleWave::min_size().get()),
            ("SwellWave", SwellWave::min_size().get()),
        ];
        for (name, stride) in strides {
            assert_eq!(stride % 16, 0, "{name} needs padding to {stride}");
        }
    }

    #[test]
    fn an_empty_wake_set_rests_on_the_surface() {
        let set = WakeSet::default();
        assert!(set.heads.iter().all(|head| head.count == 0));
        assert_eq!(set.time, 0.0);
    }

    #[test]
    fn swell_uniform_matches_the_shader_layout() {
        assert_eq!(SwellWave::min_size().get(), 32);
        assert_eq!(SwellSet::min_size().get(), 16 + 32 * MAX_SWELLS as u64);
        let types = include_str!("../shaders/water/swell_types.wesl");
        assert!(types.contains(&format!("array<SwellWave, {MAX_SWELLS}>")));
        assert!(types.contains(&format!("min(swell_set.count, {MAX_SWELLS}u)")));
        let source = include_str!("../shaders/water/swells.wesl");
        assert!(source.contains("@binding(102)"));
    }

    #[test]
    fn flat_set_rests_on_the_surface() {
        assert_eq!(SwellSet::default().height_at(3.0, -7.0, 2.0, 0.0), 0.0);
    }

    #[test]
    fn a_single_wave_traces_its_swell_profile() {
        let set = SwellSet {
            count: 1,
            waves: [
                SwellWave {
                    direction: Vec2::X,
                    amplitude: 0.2,
                    wavelength: 8.0,
                    speed: 0.0,
                    steepness: 0.0,
                    pad0: 0.0,
                    pad1: 0.0,
                },
                default(),
                default(),
                default(),
            ],
            ..default()
        };
        assert!(set.height_at(0.0, 0.0, 0.0, 0.0).abs() < 1e-6, "phase zero sits flat");
        let crest = set.height_at(2.0, 0.0, 0.0, 0.0);
        assert!((crest - 0.2).abs() < 1e-5, "quarter wavelength is the crest, got {crest}");
        assert!((set.height_at(-2.0, 0.0, 0.0, 0.0) + 0.2).abs() < 1e-5, "opposite side is the trough");
    }

    #[test]
    fn shore_vert_damp_rises_with_depth() {
        assert!(shore_vert_damp(0.0) < shore_vert_damp(2.0));
        assert!(shore_vert_damp(2.0) < shore_vert_damp(8.0));
    }

    #[test]
    fn nyquist_damp_spans_full_to_none_over_the_edge_band() {
        assert_eq!(nyquist_wave_damp(8.0, 1.0), 1.0);
        assert_eq!(nyquist_wave_damp(2.0, 1.0), 0.0);
        assert_eq!(nyquist_wave_damp(1.0, 1.0), 0.0);
        assert_eq!(nyquist_wave_damp(5.0, 0.0), 1.0);
        let mut previous = -1.0;
        for step in 0..=20 {
            let damp = nyquist_wave_damp(2.0 + step as f32 * 0.1, 1.0);
            assert!(damp >= previous - 1e-6, "the damp must rise with wavelength");
            previous = damp;
        }
    }

    #[test]
    fn nyquist_damp_scales_with_the_edge_length() {
        assert_eq!(nyquist_wave_damp(3.0, 2.0), 0.0);
        assert_eq!(nyquist_wave_damp(8.0, 2.0), 1.0);
        assert!((nyquist_wave_damp(6.0, 2.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_coarse_edge_erases_the_short_wave() {
        let short = SwellWave {
            direction: Vec2::X,
            amplitude: 0.5,
            wavelength: 3.0,
            speed: 0.0,
            steepness: 0.0,
            pad0: 0.0,
            pad1: 0.0,
        };
        let set = SwellSet {
            count: 1,
            waves: [short, default(), default(), default()],
            ..default()
        };
        assert!(
            set.height_at(0.75, 0.0, 0.0, 2.0).abs() < 1e-6,
            "a 3 m wave cannot survive a 2 m mesh"
        );
        assert!(set.height_at(0.75, 0.0, 0.0, 0.0) > 0.4);
    }

    #[test]
    fn the_shader_mirrors_the_nyquist_band() {
        let source = include_str!("../shaders/water/swell_types.wesl");
        assert!(source.contains("smoothstep(2.0 * edge_len, 4.0 * edge_len, wavelength)"));
    }

    #[test]
    fn the_fft_vertex_path_selects_the_mip_the_ring_can_resolve() {
        let source = include_str!("../shaders/water/fft.wesl");
        assert!(
            source.contains(&format!(
                "const FFT_TILE_TEXELS: f32 = {:.1};",
                crate::ocean::fft::FFT_RESOLUTION as f32
            )),
            "the shader must know the baked tile resolution to pick a mip"
        );
        assert!(
            source.contains(&format!(
                "const FFT_VERTEX_TEXEL_STEPS: f32 = {FFT_VERTEX_TEXEL_STEPS:.1};"
            )),
            "the shader must know how wide a mip texel has to be to survive the mesh"
        );
        assert!(
            source.contains(
                "max(log2(edge_len * FFT_VERTEX_TEXEL_STEPS * FFT_TILE_TEXELS / tile_size), 0.0)"
            ),
            "the mip must track the ring's vertex spacing"
        );
        assert!(
            source.contains("fft_sample_vertex_layer(fft_swell_displacement")
                && source.contains("fft_sample_vertex_layer(fft_chop_displacement"),
            "both vertex bands must go through the mip-selected sampler"
        );
    }

    #[test]
    fn a_ring_never_samples_chop_finer_than_twice_its_own_step() {
        assert!(
            FFT_VERTEX_TEXEL_STEPS >= 2.0,
            "a mesh step only carries a wave twice as long, so the sampled texel must span at \
             least two steps or the ring aliases it and disagrees with its finer neighbour"
        );
    }

    #[test]
    fn the_shader_mirrors_the_clipmap_band_limit() {
        let source = include_str!("../shaders/water/swell_types.wesl");
        assert!(
            source.contains(&format!(
                "const CLIPMAP_RING_HALF_CELLS: f32 = {:.1};",
                (CLIPMAP_RING_CELLS / 2) as f32
            )),
            "the band limit must ramp across exactly one clipmap ring"
        );
        assert!(
            source.contains("max(footprint / CLIPMAP_RING_HALF_CELLS, base_step)"),
            "the band limit must follow the vertex's own distance to the viewer, not its ring"
        );
    }

    #[test]
    fn steep_waves_drift_the_surface_horizontally() {
        let steep = SwellWave {
            direction: Vec2::X,
            amplitude: 0.3,
            wavelength: 6.0,
            speed: 1.0,
            steepness: 0.8,
            pad0: 0.0,
            pad1: 0.0,
        };
        let set = SwellSet {
            count: 1,
            waves: [steep, default(), default(), default()],
            ..default()
        };
        let offset = set.offset_at(1.0, 0.0, 0.0, 0.0);
        assert!(offset.x.abs() > 1e-3, "steepness slides the surface along the wave");
        assert!(offset.z.abs() < 1e-6, "a x-direction swell never slides sideways");
    }

    #[test]
    fn key_tracks_override_shader_identity() {
        let uuid = Uuid::new_v4();
        let ext = WaterMaterialExt {
            override_shader: Some(Handle::from(uuid)),
            ..default()
        };
        let key = WaterMaterialKey::from(&ext);
        assert_eq!(key.override_shader, Some(uuid));
    }

    #[test]
    fn defs_carry_feature_flags() {
        let defs = water_shader_defs(&WaterMaterialKey::from(&key_ext()));
        assert!(defs.contains(&ShaderDefVal::Bool("WATER_FOAM".into(), true)));
        assert!(defs.contains(&ShaderDefVal::Bool("WATER_OPTICS".into(), false)));
        assert!(defs.contains(&ShaderDefVal::Bool("WATER_RIPPLES".into(), true)));
    }

    #[test]
    fn defs_reach_both_shader_stages() {
        let key = WaterMaterialKey::from(&WaterMaterialExt {
            body_foam: true,
            ..default()
        });
        let mut descriptor = RenderPipelineDescriptor::default();
        descriptor.fragment = Some(Default::default());
        apply_water_specialization(&mut descriptor, &key);
        for def in water_shader_defs(&key) {
            assert!(
                descriptor.vertex.shader_defs.contains(&def),
                "the vertex stage is missing {def:?}"
            );
            assert!(
                descriptor
                    .fragment
                    .as_ref()
                    .unwrap()
                    .shader_defs
                    .contains(&def),
                "the fragment stage is missing {def:?}"
            );
        }
    }

    #[test]
    fn detail_uniform_matches_the_shader_layout() {
        assert_eq!(WaterDetail::min_size().get(), 56);
        let source = include_str!("../shaders/water/detail.wesl");
        for field in [
            "drift",
            "detail_scale",
            "flow_scale",
            "flow_speed",
            "flow_strength",
            "layer_ratio",
            "gradient_step",
            "blend_a",
            "blend_b",
            "normal_gain",
            "foam_gain",
            "lean_gain",
        ] {
            assert!(
                source.contains(&format!("{field}:")),
                "detail.wesl is missing the `{field}` field"
            );
        }
        assert!(source.contains("@binding(105)"));
    }

    #[test]
    fn unresolved_detail_becomes_roughness_instead_of_a_mirror() {
        let detail = include_str!("../shaders/water/detail.wesl");
        assert!(
            detail.contains("detail_resolved(slow_wavelength, footprint)"),
            "each detail octave must be kept only while the pixel footprint resolves it"
        );
        assert!(
            detail.contains("(1.0 - slow_kept)"),
            "the discarded fraction of an octave must be handed to the LEAN covariance"
        );
        assert!(
            detail.contains("atan2(align.y, align.x)"),
            "hex tiles must rotate toward the local flow"
        );
        assert!(
            detail.contains("lean_scale * lean_scale"),
            "the LEAN covariance must carry the same normal gain the kept octaves get, or the \
             roughness it replaces is far rougher than the normals it stands in for"
        );
        let water = include_str!("../shaders/water/water.wesl");
        assert!(
            water.contains("lean_eigen(lean_cov)"),
            "the LEAN covariance must reach the fragment shader"
        );
        assert!(
            water.contains("lean_perceptual_roughness(lean, detail.lean_gain)"),
            "LEAN must broaden the specular roughness instead of leaving a mirror"
        );
    }

    #[test]
    fn dye_uniform_matches_the_shader_layout() {
        assert_eq!(WaterDye::min_size().get(), 48);
        let source = include_str!("../shaders/water/dye.wesl");
        for field in [
            "shallow",
            "deep",
            "beers_law",
            "depth_offset",
            "tint_exponent",
        ] {
            assert!(
                source.contains(&format!("{field}:")),
                "dye.wesl is missing the `{field}` field"
            );
        }
        assert!(source.contains("@binding(106)"));
    }

    #[test]
    fn caustics_uniform_matches_the_shader_layout() {
        assert_eq!(WaterCaustics::min_size().get(), 16);
        let source = include_str!("../shaders/water/caustics.wesl");
        for field in ["strength", "scale", "speed", "sharpness"] {
            assert!(
                source.contains(&format!("{field}:")),
                "caustics.wesl is missing the `{field}` field"
            );
        }
        assert!(source.contains("@binding(107)"));
    }

    #[test]
    fn fft_uniform_matches_the_shader_layout() {
        assert_eq!(FftWaterParams::min_size().get(), 80);
        let source = include_str!("../shaders/water/fft_types.wesl");
        for field in [
            "swell_tile_size",
            "swell_period",
            "swell_strength",
            "swell_fade_start",
            "swell_fade_end",
            "chop_tile_size",
            "chop_period",
            "chop_strength",
            "chop_fade_start",
            "chop_fade_end",
            "cap_tile_size",
            "cap_period",
            "cap_strength",
            "cap_fade_start",
            "cap_fade_end",
            "whitecap_threshold",
            "whitecap_gain",
            "frames",
        ] {
            assert!(
                source.contains(&format!("{field}:")),
                "fft_types.wesl is missing the `{field}` field"
            );
        }
        for binding in ["@binding(108)", "@binding(109)", "@binding(110)", "@binding(111)", "@binding(112)", "@binding(113)", "@binding(134)"] {
            assert!(source.contains(binding), "fft_types.wesl is missing {binding}");
        }
    }

    #[test]
    fn defs_carry_the_fft_flag() {
        let off = water_shader_defs(&WaterMaterialKey::from(&WaterMaterialExt::default()));
        assert!(off.contains(&ShaderDefVal::Bool("WATER_FFT".into(), false)));
        let on = water_shader_defs(&WaterMaterialKey::from(&WaterMaterialExt {
            fft: true,
            ..default()
        }));
        assert!(on.contains(&ShaderDefVal::Bool("WATER_FFT".into(), true)));
    }

    #[test]
    fn params_carry_the_refraction_strength() {
        let source = include_str!("../shaders/water/types.wesl");
        assert!(source.contains("refraction: f32,"));
        assert_eq!(WaterParams::min_size().get(), 208);
    }

    #[test]
    fn defs_carry_the_ported_feature_flags() {
        let defs = water_shader_defs(&WaterMaterialKey::from(&WaterMaterialExt::default()));
        for name in [
            "WATER_DETAIL",
            "WATER_DYE",
            "WATER_CAUSTICS",
            "WATER_REFRACT",
        ] {
            assert!(
                defs.contains(&ShaderDefVal::Bool(name.into(), true)),
                "{name} must default on"
            );
        }
    }

    #[test]
    fn the_override_shader_replaces_only_the_fragment() {
        let uuid = Uuid::new_v4();
        let key = WaterMaterialKey::from(&WaterMaterialExt {
            override_shader: Some(Handle::from(uuid)),
            ..default()
        });
        let mut descriptor = RenderPipelineDescriptor::default();
        descriptor.fragment = Some(Default::default());
        let vertex_shader = descriptor.vertex.shader.clone();
        apply_water_specialization(&mut descriptor, &key);
        assert_eq!(descriptor.fragment.as_ref().unwrap().shader, Handle::from(uuid));
        assert_eq!(descriptor.vertex.shader, vertex_shader);
    }

    #[test]
    fn coast_uniform_matches_the_shader_layout() {
        assert_eq!(WaterCoast::min_size().get(), 40);
        let source = include_str!("../shaders/water/coast.wesl");
        for field in [
            "swash_amplitude",
            "swash_speed",
            "swash_wavelength",
            "swash_reach",
            "feather_depth",
            "foam_bands",
            "lap_scale",
            "swell_dir",
        ] {
            assert!(
                source.contains(&format!("{field}:")),
                "coast.wesl is missing the `{field}` field"
            );
        }
        assert!(source.contains("@binding(120)"));
    }

    #[test]
    fn the_cliff_response_mirrors_its_rust_constants() {
        let source = include_str!("../shaders/water/coast.wesl");
        assert!(
            source.contains("smoothstep(COAST_CLIFF_SLOPE_LOW, COAST_CLIFF_SLOPE_HIGH"),
            "a face only counts as a cliff once it turns up past the beach's own slope"
        );
        assert!(
            source.contains("mix(damp, 1.0 + COAST_CLIFF_SURGE * wave.impact, wave.cliff)"),
            "a cliff must hand back the wave energy the beach would have damped"
        );
        assert!(
            source.contains("coast.swell_dir - 2.0 * dot(coast.swell_dir, seaward) * seaward"),
            "the clapotis rides the swell reflected off the cliff face"
        );
        assert!(
            source.contains("coast_cliff_impact(cliff, landward)"),
            "a swell strikes a face by travelling landward, never seaward"
        );
        assert!(
            source.contains("const COAST_CLIFF_STENCIL: f32 = 2.5;"),
            "a face must be felt a whole stencil away, not one terrain texel away"
        );
        assert!(
            source.contains("wave.impact * churn * lace"),
            "impact must reach the foam once, or an oblique face foams nothing at all"
        );
    }

    #[test]
    fn the_cliff_faces_only_the_swell_that_runs_at_it() {
        let mut swells = SwellSet::default();
        swells.count = 2;
        swells.waves[0] = SwellWave {
            direction: Vec2::Y,
            amplitude: 0.2,
            ..SwellWave::default()
        };
        swells.waves[1] = SwellWave {
            direction: Vec2::X,
            amplitude: 1.0,
            ..SwellWave::default()
        };
        assert!(swells.dominant_direction().angle_to(Vec2::X) < 0.3);
    }

    #[test]
    fn a_flat_sea_still_faces_somewhere() {
        assert_eq!(SwellSet::default().dominant_direction(), Vec2::Y);
    }

    #[test]
    fn defs_carry_the_coast_flag() {
        let on = water_shader_defs(&WaterMaterialKey::from(&WaterMaterialExt::default()));
        assert!(on.contains(&ShaderDefVal::Bool("WATER_COAST".into(), true)));
        let off = water_shader_defs(&WaterMaterialKey::from(&WaterMaterialExt {
            coast: false,
            ..default()
        }));
        assert!(off.contains(&ShaderDefVal::Bool("WATER_COAST".into(), false)));
    }

    #[test]
    fn the_coast_damp_keeps_a_residual_at_the_waterline() {
        let coast = WaterCoast::default();
        assert!(coast.vert_damp(0.0) > 0.0, "shallow water still laps");
        assert!(coast.vert_damp(0.0) < coast.vert_damp(2.0));
        assert!(coast.vert_damp(2.0) < coast.vert_damp(8.0));
        assert!((coast.vert_damp(8.0) - 1.0).abs() < 1.0e-5, "deep water keeps the full swell");
        assert!(coast.vert_damp(0.0) <= coast.lap_scale + 1.0e-5);
    }

    #[test]
    fn the_swash_fades_off_beach_and_offshore() {
        let coast = WaterCoast {
            swash_reach: 0.2,
            ..default()
        };
        assert_eq!(
            coast.swash_at(-0.5, std::f32::consts::FRAC_PI_2),
            0.0,
            "past the run-up the sand stays dry"
        );
        assert!(coast.swash_at(0.0, std::f32::consts::FRAC_PI_2) > 0.0);
        assert_eq!(coast.swash_at(10.0, std::f32::consts::FRAC_PI_2), 0.0, "no lap in deep water");
    }

    #[test]
    fn waves_shorten_as_they_shoal() {
        let coast = WaterCoast::default();
        let cutoff = coast.cutoff_depth();
        assert!((coast.wavenumber(cutoff * 3.0) - coast.wavenumber0()).abs() < 1.0e-5);
        assert!((coast.wavenumber(cutoff) - coast.wavenumber0()).abs() < 1.0e-5);
        let mid = coast.wavenumber(cutoff * 0.25);
        assert!(mid > coast.wavenumber0());
        assert!((mid / coast.wavenumber0() - 2.0).abs() < 1.0e-4, "k scales as 1/sqrt(h)");
        assert!(coast.wavenumber(0.0) >= mid);
    }

    #[test]
    fn the_shoal_phase_is_monotonic_and_smooth_across_the_cutoff() {
        let coast = WaterCoast::default();
        let cutoff = coast.cutoff_depth();
        let step = cutoff / 200.0;
        let mut previous = coast.shoal_phase(cutoff * 0.2, 0.4);
        let mut previous_rate = 0.0;
        let mut depth = cutoff * 0.2;
        while depth < cutoff * 2.0 {
            depth += step;
            let phase = coast.shoal_phase(depth, 0.4);
            assert!(phase > previous, "phase must grow offshore at {depth} m");
            let rate = (phase - previous) / step;
            if previous_rate > 0.0 {
                assert!(
                    (rate - previous_rate).abs() <= 0.1 * previous_rate,
                    "phase gradient jumps at {depth} m: {rate} after {previous_rate}"
                );
            }
            previous_rate = rate;
            previous = phase;
        }
    }

    #[test]
    fn the_crest_steepens_only_where_the_wave_breaks() {
        let coast = WaterCoast::default();
        assert!((coast.break_skew(0.0) - COAST_CREST_SKEW).abs() < 1.0e-6);
        assert!(coast.break_skew(0.5) < coast.break_skew(0.0));
        assert_eq!(coast.break_skew(COAST_BREAK_DEPTH), 0.0);
        assert_eq!(coast.break_skew(9.0), 0.0);
    }

    #[test]
    fn a_skewed_crest_peaks_early() {
        let coast = WaterCoast::default();
        assert!((coast.crest(std::f32::consts::FRAC_PI_2, 0.0) - 1.0).abs() < 1.0e-6);
        let mut peak = f32::MIN;
        let mut peak_phase = 0.0;
        for step in 0..4096 {
            let phase = step as f32 * TAU / 4096.0;
            let value = coast.crest(phase, COAST_CREST_SKEW);
            if value > peak {
                peak = value;
                peak_phase = phase;
            }
        }
        assert!(peak > 1.0, "the skew must add height to the crest");
        assert!(
            peak_phase < std::f32::consts::FRAC_PI_2,
            "the crest leans shoreward, peaked at {peak_phase}"
        );
    }

    #[test]
    fn the_backwash_gate_opens_only_where_the_wave_breaks() {
        let coast = WaterCoast::default();
        assert!((coast.backwash_gate(0.0) - 1.0).abs() < 1.0e-6, "the beach drains");
        assert!(coast.backwash_gate(0.6) < coast.backwash_gate(0.3));
        assert!(coast.backwash_gate(0.6) > 0.0 && coast.backwash_gate(0.6) < 1.0);
        assert_eq!(coast.backwash_gate(COAST_BACKWASH_DEPTH), 0.0, "offshore the lap is symmetric");
        assert_eq!(coast.backwash_gate(9.0), 0.0);
    }

    #[test]
    fn the_bore_is_a_sharp_crest_over_a_long_drawdown() {
        let coast = WaterCoast::default();
        let phases: Vec<f32> = (0..4096).map(|step| step as f32 * TAU / 4096.0).collect();
        let extremes = |gate: f32| {
            let values: Vec<f32> = phases
                .iter()
                .map(|phase| coast.runup(*phase, COAST_CREST_SKEW, gate))
                .collect();
            let peak = values.iter().cloned().fold(f32::MIN, f32::max);
            let trough = values.iter().cloned().fold(f32::MAX, f32::min);
            (peak, trough)
        };
        let (bore_peak, bore_trough) = extremes(1.0);
        let (lap_peak, lap_trough) = extremes(0.0);
        assert!(bore_peak > 0.6, "the bore stands up, got {bore_peak}");
        assert!(
            bore_trough < -0.1,
            "the backwash draws the level below still water, got {bore_trough}"
        );
        let bore_swing = bore_peak / -bore_trough;
        let lap_swing = lap_peak / -lap_trough;
        assert!(
            bore_swing > lap_swing * 2.0,
            "the shallow profile is one-sided where the deep lap is symmetric: {bore_swing} against {lap_swing}"
        );
    }

    #[test]
    fn the_bore_blends_in_without_a_step() {
        let coast = WaterCoast::default();
        let mut previous = coast.swash_at(2.0, 1.0);
        let mut depth = 2.0;
        while depth > 0.0 {
            depth -= 0.005;
            let value = coast.swash_at(depth, 1.0);
            assert!(
                (value - previous).abs() < 0.01,
                "the swash steps at {depth} m: {value} after {previous}"
            );
            previous = value;
        }
    }

    #[test]
    fn the_runup_slope_is_the_runup() {
        let coast = WaterCoast::default();
        for gate in [0.0, 0.5, 1.0] {
            for skew in [0.0, COAST_CREST_SKEW] {
                for step in 1..64 {
                    let phase = step as f32 * TAU / 64.0;
                    if phase.sin() < 0.1 {
                        continue;
                    }
                    let h = 1.0e-3;
                    let numeric = (coast.runup(phase + h, skew, gate)
                        - coast.runup(phase - h, skew, gate))
                        / (2.0 * h);
                    let analytic = coast.runup_slope(phase, skew, gate);
                    assert!(
                        (numeric - analytic).abs() < 1.0e-2,
                        "the slope disagrees with the height at {phase}: {analytic} vs {numeric}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_backwash_leaves_foam_on_the_foreshore() {
        let coast = WaterCoast {
            swash_reach: 0.6,
            ..default()
        };
        for (rest_depth, floor) in [(-0.3, 0.25), (-0.15, 0.5), (-0.05, 0.5), (0.05, 0.5)] {
            let gate = coast.backwash_gate(rest_depth);
            let skew = coast.break_skew(rest_depth);
            let band = coast.lap_band(rest_depth);
            let peak = (0..512)
                .map(|step| coast.backwash_foam(step as f32 * TAU / 512.0, skew, gate, band, 0.5))
                .fold(0.0_f32, f32::max);
            assert!(
                peak > floor,
                "the foreshore at rest depth {rest_depth} barely froths: peak {peak}"
            );
        }
    }

    #[test]
    fn the_runup_slope_reaches_its_normalising_peak() {
        let coast = WaterCoast::default();
        let peak = (0..512)
            .map(|step| coast.runup_slope(step as f32 * TAU / 512.0, 0.0, 1.0).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            (peak - COAST_RUNUP_SLOPE_PEAK).abs() < 0.15,
            "the bore's steepest slope is {peak}, so the foam normalization by \
             {COAST_RUNUP_SLOPE_PEAK} no longer maps it onto full scale"
        );
    }

    #[test]
    fn the_cpu_coast_mirrors_the_shader() {
        let source = include_str!("../shaders/water/coast.wesl");
        assert!(source.contains("sin(phase) + skew * sin(2.0 * phase)"));
        assert!(source.contains("cos(phase) + 2.0 * skew * cos(2.0 * phase)"));
        assert!(source.contains("mix(lap, coast_bore(phase) + coast_drawdown(phase), gate)"));
        assert!(
            source.contains("mix(lap, coast_bore_slope(phase) + coast_drawdown_slope(phase), gate)")
        );
        assert!(source.contains(&format!("COAST_GRAVITY: f32 = {COAST_GRAVITY}")));
        assert!(source.contains(&format!("COAST_CREST_SKEW: f32 = {COAST_CREST_SKEW}")));
        for (name, value) in [
            ("COAST_BREAK_DEPTH", COAST_BREAK_DEPTH),
            ("COAST_SHOAL_FLOOR", COAST_SHOAL_FLOOR),
            ("COAST_BACKWASH_DEPTH", COAST_BACKWASH_DEPTH),
            ("COAST_BORE_SHARPNESS", COAST_BORE_SHARPNESS),
            ("COAST_BACKWASH_GAIN", COAST_BACKWASH_GAIN),
            ("COAST_BACKWASH_LAG", COAST_BACKWASH_LAG),
            ("COAST_RIB_FLOOR", COAST_RIB_FLOOR),
            ("COAST_RUNUP_SLOPE_PEAK", COAST_RUNUP_SLOPE_PEAK),
            ("COAST_BACKWASH_FOAM_GAIN", COAST_BACKWASH_FOAM_GAIN),
            ("COAST_BORE_FRONT_GAIN", COAST_BORE_FRONT_GAIN),
            ("COAST_BORE_FRONT_SHARP", COAST_BORE_FRONT_SHARP),
        ] {
            let spelling = format!("{name}: f32 = {value}");
            assert!(source.contains(&spelling), "{spelling} is missing");
        }
        assert!(source.contains("let draining = pow(max(-rate, 0.0), 1.5);"));
    }

    #[test]
    fn uniform_matches_the_shader_layout() {
        assert_eq!(UnderwaterPostProcess::min_size().get(), 384);
    }

    #[test]
    fn shader_declares_the_same_uniform_fields() {
        let source = include_str!("../shaders/post_process/underwater.wesl");
        for field in [
            "optics: WaterOptics,",
            "swells: SwellSet,",
            "water_height:",
            "time:",
            "meniscus_thickness:",
            "distortion_strength:",
            "enabled:",
            "fft_swell_height:",
            "fft_on:",
            "fft_swell_slope:",
            "shaft_gain:",
            "shaft_anisotropy:",
            "shaft_range:",
            "meniscus_color:",
            "eye_sub:",
            "terrain_field: WorldField,",
            "wet_lens:",
            "shaft_steps:",
        ] {
            assert!(
                source.contains(field),
                "underwater.wesl is missing the `{field}` uniform field"
            );
        }
        assert!(source.contains("@binding(4)"));
    }

    #[test]
    fn disabled_by_default() {
        assert_eq!(UnderwaterPostProcess::default().enabled, 0);
    }

    #[test]
    fn the_meniscus_band_matches_the_shader_transition() {
        let settings = UnderwaterPostProcess::default();
        assert!(
            (settings.meniscus_band() - settings.meniscus_thickness * MENISCUS_BAND_SCALE).abs()
                < 1e-9
        );
        assert!(UnderwaterPostProcess { meniscus_thickness: 0.0, ..default() }.meniscus_band() > 0.0);
        let source = include_str!("../shaders/post_process/underwater.wesl");
        assert!(
            source.contains(&format!(
                "settings.meniscus_thickness * {MENISCUS_BAND_SCALE}"
            )),
            "underwater.wesl must fade across the same band the CPU reports"
        );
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
                ring_materials: vec![],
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
    fn an_unset_binding_gets_a_placeholder_of_its_own_dimension() {
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial::default());
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(materials)
            .insert_resource(Assets::<Image>::default())
            .add_systems(Update, bind_water_placeholders);
        app.update();

        let world = app.world();
        let extension = &world
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap()
            .extension;
        let images = world.resource::<Assets<Image>>();
        assert_eq!(
            images
                .get(&extension.body_sdf)
                .expect("the hull field placeholder exists")
                .texture_descriptor
                .dimension,
            TextureDimension::D3,
            "binding 104 is a volume, so bevy's flat fallback image is rejected by wgpu"
        );
        let swell = images
            .get(&extension.swell_displacement)
            .expect("the swell placeholder exists");
        assert!(
            swell.texture_descriptor.size.depth_or_array_layers > 1,
            "the swell bindings are arrays, so a single-layer view is rejected by wgpu"
        );
        assert_ne!(extension.vt_table, Handle::default());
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
                ring_materials: vec![],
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
            ring_materials: vec![],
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
                ring_materials: vec![],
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
                ring_materials: vec![],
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
                ring_materials: vec![],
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
    fn the_vertex_band_limit_is_continuous_across_ring_borders() {
        use crate::render::mesh::ring_step;
        let east = |distance: f32| clipmap_edge_length(CLIPMAP_BASE_STEP, Vec2::new(distance, 0.0), Vec2::ZERO);
        assert_eq!(
            clipmap_edge_length(CLIPMAP_BASE_STEP, Vec2::ZERO, Vec2::ZERO),
            CLIPMAP_BASE_STEP,
            "the ring a viewer stands in keeps the base step"
        );
        assert_eq!(
            clipmap_edge_length(0.0, Vec2::new(500.0, 0.0), Vec2::ZERO),
            0.0,
            "an inland surface is not a clipmap and must not band-limit"
        );
        for ring in 0..CLIPMAP_RINGS {
            let step = ring_step(ring);
            assert!(
                (east(32.0 * step) - step).abs() < 1.0e-6,
                "ring {ring} must band-limit to its own spacing at its outer border"
            );
            if ring > 0 {
                assert!(
                    (east(16.0 * step) - ring_step(ring - 1)).abs() < 1.0e-6,
                    "ring {ring} must meet the finer ring at that ring's spacing"
                );
            }
        }
        let mut previous = 0.0;
        for metre in 0..2000 {
            let edge = east(metre as f32 * 0.25);
            assert!(edge >= previous - 1.0e-6, "the band limit must never shrink");
            previous = edge;
        }
    }

    #[test]
    fn every_sea_ring_shares_one_clipmap_material() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState::default())
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<Image>>()
            .init_resource::<Assets<WaterMaterial>>()
            .init_resource::<WaterQualityConfig>()
            .add_systems(Startup, setup_water_surface);
        app.update();

        let handles: Vec<Handle<WaterMaterial>> = app
            .world()
            .iter_entities()
            .filter(|entity| entity.get::<Sea>().is_some())
            .filter_map(|entity| entity.get::<MeshMaterial3d<WaterMaterial>>())
            .map(|bound| bound.0.clone())
            .collect();
        assert_eq!(handles.len(), CLIPMAP_RINGS as usize);
        let unique: std::collections::HashSet<_> = handles.iter().collect();
        assert_eq!(
            unique.len(),
            1,
            "one material serves every ring, so a frame dirties it once"
        );
        let materials = app.world().resource::<Assets<WaterMaterial>>();
        let material = materials
            .get(handles.first().expect("a ring material"))
            .expect("the ring material");
        assert!(
            (material.extension.params.clipmap_base_step - CLIPMAP_BASE_STEP).abs() < 1.0e-6,
            "every ring derives its own step from the base, so none carries its own constant"
        );
        assert_eq!(nyquist_wave_damp(40.0, ring_step_of(0)), 1.0);
        assert!(
            nyquist_wave_damp(40.0, ring_step_of(CLIPMAP_RINGS - 1)) < 1.0e-3,
            "a swell a coarse ring cannot resolve has to be filtered out"
        );
    }

    fn ring_step_of(ring: u32) -> f32 {
        crate::render::mesh::ring_step(ring)
    }

    #[test]
    fn every_ring_material_follows_the_sea_state() {
        let mut materials = Assets::<WaterMaterial>::default();
        let near = materials.add(WaterMaterial::default());
        let far = materials.add(WaterMaterial::default());
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(SeaState {
                refraction: 0.9,
                ..default()
            })
            .insert_resource(WaterSurface {
                material: near.clone(),
                ring_materials: vec![far.clone()],
            })
            .insert_resource(materials)
            .add_systems(Update, sync_water_params);
        app.update();

        {
            let materials = app.world().resource::<Assets<WaterMaterial>>();
            for handle in [&near, &far] {
                assert!(
                    (materials.get(handle).unwrap().extension.params.refraction - 0.9).abs()
                        < 1.0e-6,
                    "the coarse rings must not freeze while the sea animates"
                );
            }
        }

        let toggled = WaterSurface {
            material: near.clone(),
            ring_materials: vec![far.clone()],
        };
        let mut materials = app.world_mut().resource_mut::<Assets<WaterMaterial>>();
        flip_material_flag(Some(&toggled), &mut materials, "Water detail", |ext| {
            &mut ext.detail
        });
        for handle in [&near, &far] {
            assert!(
                !materials.get(handle).unwrap().extension.detail,
                "a console toggle flips every ring, not just the first"
            );
        }
    }
}
