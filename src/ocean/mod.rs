use std::f32::consts::TAU;

use bevy::prelude::*;

use crate::SeaBed;
use crate::ocean::coast_bake::{CoastalField, coast_swash_baked_at};
use crate::ocean::fft::{
    FftBandConfig, FftBakeReceiver, FftSwellField, FftWaterTextures, fft_derivatives_image,
    fft_displacement_image,
};
use crate::render::{
    COAST_SLOPE_CEILING, COAST_SLOPE_FLOOR, COAST_WOBBLE, SwellSet, SwellWave, WaterCaustics,
    WaterCoast, WaterDetail, WaterDye, WaterOptics, shore_vert_damp,
};
use bevy_shader_kit::lerp;

pub mod coast_bake;
pub mod fft;
pub mod forcing;
pub mod gpu_fft;
pub mod hex_tiling;
pub mod lean;
pub mod quality;

pub use forcing::{SurfaceForcing, gerstner_steepness_sum, gerstner_wave};
pub use hex_tiling::*;
pub use lean::*;

#[derive(Resource, Default)]
pub struct SeaViewer {
    pub position: Vec3,
}

#[derive(Resource, Clone, Debug)]
pub struct OceanConfig {
    pub enabled: bool,
    pub fft_swell: FftBandConfig,
    pub fft_chop: FftBandConfig,
    pub swells: SwellSet,
}

impl Default for OceanConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            fft_swell: FftBandConfig::SWELL,
            fft_chop: FftBandConfig::CHOP,
            swells: SwellSet::default(),
        }
    }
}

pub(crate) fn apply_ocean_swells(mut sea: ResMut<SeaState>, config: Res<OceanConfig>) {
    if config.swells.count > 0 {
        sea.swells = config.swells;
    }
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
        (
            lerp(MODERATE_SWELL, STORM_SWELL, t),
            lerp(MODERATE_CHOP, STORM_CHOP, t),
        )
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
        let mut height = swell.height_at(x, z, time, swell_gain);
        if let Some(chop) = self.fft_chop.as_ref() {
            height += chop.height_at(x, z, time, chop_gain);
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
            baked: 0.0,
            swell_dir: self.effective_swells().dominant_direction(),
        }
    }

    pub fn shore_surface_height_at(&self, bed: &dyn SeaBed, x: f32, z: f32, time: f32) -> f32 {
        self.surface_height_at(bed, x, z, time, true)
    }

    pub fn shore_surface_height_at_baked(
        &self,
        bed: &dyn SeaBed,
        coastal: &CoastalField,
        x: f32,
        z: f32,
        time: f32,
    ) -> f32 {
        self.surface_height_at_coastal(bed, Some(coastal), x, z, time, true)
    }

    pub fn puddle_surface_height_at(&self, bed: &dyn SeaBed, x: f32, z: f32, time: f32) -> f32 {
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
        self.surface_height_at_coastal(bed, None, x, z, time, open_water)
    }

    fn surface_height_at_coastal(
        &self,
        bed: &dyn SeaBed,
        coastal_field: Option<&CoastalField>,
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
        let swash = if coastal {
            match coastal_field {
                Some(field) => {
                    coast_swash_baked_at(field, bed, self.sea_level, &coast, x, z, time)
                }
                None => self.swash_height_at(bed, x, z, time),
            }
        } else {
            0.0
        };
        self.sea_level + sea_surface_offset(swell, swash, rest_depth)
    }

    pub fn swash_height_at(&self, bed: &dyn SeaBed, x: f32, z: f32, time: f32) -> f32 {
        if !self.coast_enabled || !self.swells_enabled {
            return 0.0;
        }
        coast_swash_at(bed, self.sea_level, &self.coast_uniform(), x, z, time)
    }

    pub fn swell_displacement_at(&self, bed: &dyn SeaBed, x: f32, z: f32, time: f32) -> f32 {
        self.shore_surface_height_at(bed, x, z, time) - self.sea_level
    }

    pub fn inland_swell_displacement_at(&self, bed: &dyn SeaBed, x: f32, z: f32, time: f32) -> f32 {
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
        format!(
            "Wet sand: {}",
            if self.wetness_enabled { "on" } else { "off" }
        )
    }

    pub fn toggle_coast(&mut self) -> String {
        self.coast_enabled = !self.coast_enabled;
        format!(
            "Coastal waves: {}",
            if self.coast_enabled { "on" } else { "off" }
        )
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
const SUN_RADIANCE_PER_LUX: f32 = 1.0 / bevy::light::light_consts::lux::AMBIENT_DAYLIGHT;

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
    let slope = gradient.length().clamp(COAST_SLOPE_FLOOR, COAST_SLOPE_CEILING);
    let depth = (sea_level - bed.ground_height(x, z)).max(0.0);
    let wobble_arg = x * COAST_WOBBLE.x + z * COAST_WOBBLE.y + time * COAST_WOBBLE_RATE;
    coast.shoal_phase(depth, slope) + coast.omega() * time + 0.4 * wobble_arg.sin()
}

pub fn coast_swash_at(
    bed: &dyn SeaBed,
    sea_level: f32,
    coast: &WaterCoast,
    x: f32,
    z: f32,
    time: f32,
) -> f32 {
    let rest_depth = sea_level - bed.ground_height(x, z);
    let phase = coast_phase_at(bed, sea_level, coast, x, z, time);
    coast.swash_at(rest_depth, phase)
}

pub fn sea_surface_offset(swell: f32, swash: f32, rest_depth: f32) -> f32 {
    let trough_floor = -(rest_depth - TROUGH_CLEARANCE).max(0.0);
    (swell + swash).max(trough_floor)
}

pub(crate) fn poll_fft_bake(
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
                error!(
                    "FFT bake thread ended without a result; the surface stays on swell fallback"
                );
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
        swell.resolution,
        swell.frames,
        swell.mip_levels,
        chop.resolution,
        chop.frames,
        chop.mip_levels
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

pub(crate) fn drive_sea_level(time: Res<Time>, mut sea_state: ResMut<SeaState>) {
    let phase = sea_state
        .tides_enabled
        .then_some(TAU * time.elapsed_secs() / sea_state.tide_period);
    let (level, rate) = sea_level_at(&sea_state, phase);
    sea_state.sea_level = level;
    sea_state.level_rate = rate;
    let wet_target =
        sea_state.sea_level + sea_state.effective_swash_amplitude() + SWASH_RUNUP_CLEARANCE;
    sea_state.wetness_height =
        wet_target.max(sea_state.wetness_height - WETNESS_DECAY * time.delta_secs());
}

pub(crate) fn sync_sea_sun(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocean::fft::{FftBandConfig, bake_band};
    use crate::render::mesh::{Sea, SeaRing, sync_water_clipmap};
    use bevy::time::TimeUpdateStrategy;

    #[test]
    fn the_ocean_config_seeds_the_sea_swells() {
        let mut swells = SwellSet::default();
        swells.count = 2;
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<SeaState>()
            .insert_resource(OceanConfig {
                swells,
                ..default()
            })
            .add_systems(Startup, apply_ocean_swells);
        app.update();
        assert_eq!(app.world().resource::<SeaState>().swells.count, 2);
    }

    #[test]
    fn the_default_ocean_config_leaves_the_sea_swells_alone() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<SeaState>()
            .init_resource::<OceanConfig>()
            .add_systems(Startup, apply_ocean_swells);
        app.update();
        assert_eq!(
            app.world().resource::<SeaState>().swells,
            SeaState::default().swells
        );
    }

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
    fn swells_off_flatten_the_surface() {
        let sea = SeaState {
            sea_level: 1.0,
            swells_enabled: false,
            ..default()
        };
        for step in 0..12 {
            let time = step as f32 * 0.7;
            assert_eq!(
                sea.sea_level + sea.effective_swells().height_at(4.0, -9.0, time, 0.0),
                1.0
            );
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
    fn a_flat_swell_set_rests_on_the_sea_level() {
        let sea = SeaState {
            sea_level: 1.5,
            swells: SwellSet::default(),
            ..default()
        };
        assert_eq!(
            sea.sea_level + sea.effective_swells().height_at(3.0, -8.0, 4.0, 0.0),
            1.5
        );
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
        assert!(
            sea.flooded_surface_height_at(&shore, 0.0, 0.0, 1.0)
                .is_some()
        );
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
            assert!(
                upper.0 >= lower.0 && upper.1 >= lower.1,
                "weather must ramp up"
            );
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
        let low =
            sea_level_at(&sea, Some(3.0 * TAU / 4.0)).0 - (sea.base_level - sea.tide_amplitude);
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
            heights
                .windows(2)
                .any(|pair| (pair[1] - pair[0]).abs() > 1e-4),
            "the fft swell must move the shore surface"
        );
        let start = sea.shore_surface_height_at(&shore, 3.0, -4.0, 0.0);
        let looped = sea.shore_surface_height_at(&shore, 3.0, -4.0, band.loop_period);
        assert!(
            (start - looped).abs() < 1e-4,
            "the loop must close at the shore too"
        );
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
            (optics.sun_illuminance.x - 1.0).abs() < 1.0e-3,
            "the default daylight lux maps onto the top of the water's in-scatter range"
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
            assert!(
                height >= -1.0e-3,
                "the swash opened a hole below the sand at t={step}"
            );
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
}
