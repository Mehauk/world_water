use bevy::{
    asset::embedded_asset,
    pbr::MaterialPlugin,
    prelude::*,
    shader::load_shader_library,
};
use bevy_shader_kit::{PostProcessPlugin, sync_dynamic_params_for};

pub mod bodies;
pub mod boat;
pub mod buoyancy;
pub mod ocean;
pub mod query;
pub mod render;
pub mod simulation;

pub use simulation::ripples;
pub use simulation::wake;

include!("generated_shaders.rs");

pub use bodies::flow_edit::{FlowBrush, FlowEdit, FlowEditLayer, FlowGrid, FlowSpline};
pub use bodies::lbm_bake::*;
pub use bodies::vt::*;
pub use bodies::vt_atlas::{VtAtlasConfig, VtFrameParams, WaterVtAtlas};
pub use bodies::{
    BodyOverrideChannels, LocalReflectionSphere, MAX_WATER_BODY_MATERIALS, OceanExclusionZone,
    WaterBodies, WaterBody, WaterBodyId, WaterBodyKind, WaterBodyMaterial, WaveSpectrumWeights,
};
pub use ocean::fft::*;
pub use ocean::forcing::{SurfaceForcing, gerstner_steepness_sum, gerstner_wave};
pub use ocean::hex_tiling::*;
pub use ocean::lean::*;
pub use ocean::quality::{PassBudget, WaterQuality, WaterQualityConfig, vram_bytes};
pub use ocean::{
    DyeBand, SeaState, SeaViewer, coast_phase_at, coast_swash_at, sea_surface_offset,
    terrain_gradient, weather_gains, weather_strengths,
};
pub use query::{
    WaterQuery, WaterSample, beer_lambert, light_shaft_intensity, submerged_at,
};
pub use render::foam_trail::{FoamTrailGrid, FoamTrailGpuPlugin, FoamTrailUniform};
pub use render::hull_speed::HullSpeedHistory;
pub use render::mesh::{Sea, SeaRing};
pub use render::prepass::*;
pub use render::surface_prepass::{WaterPrepassMirror, WaterPrepassView, WaterSurfacePrepassPlugin};
pub use render::surface_wave::{
    SurfaceWaveGrid, SurfaceWaveGpuPlugin, SurfaceWaveSimUniform, SurfaceWaveUniform, WaveObstacle,
};
pub use render::swe::{
    SWE_SPRAY_SHADER, SweField, SweFieldUniform, SweFoamUniform, SweGpuPlugin, SweParticleUniform,
    SweSimUniform, SweSprayUniform, SweSprayView, SweSpring,
};
pub use render::{
    COAST_BORE_SHARPNESS, COAST_BREAK_DEPTH, COAST_BACKWASH_DEPTH, COAST_BACKWASH_GAIN,
    COAST_BACKWASH_LAG, COAST_CREST_SKEW, COAST_GRAVITY, COAST_LAP_DEPTH, COAST_SHOAL_FLOOR,
    COAST_SHORE_ZONE, COAST_SLOPE_CEILING, COAST_SLOPE_FLOOR, COAST_WOBBLE, FftWaterParams,
    KELVIN_SLOPE, MAX_OBSTACLE_VOLUMES, MAX_RIPPLES, MAX_SWELLS, MAX_WAKES, MAX_WAKE_NODES,
    MAX_WAKE_NODES_PER_HEAD,
    MAX_WAKE_SURGES, MENISCUS_BAND_SCALE, MIN_MENISCUS_BAND, RippleSet, RippleWave, SHOAL_DEPTH,
    SwellSet,
    SwellWave, UnderwaterPostProcess, WakeHead, WakeNode, WakeSet, WakeSurge, WaterCaustics,
    WaterCoast, WaterDetail, WaterDye, WaterMaterial, WaterMaterialExt, WaterMaterialKey,
    WaterOptics, WaterParams, WaterSurface, WorldField, apply_water_specialization,
    flip_material_flag, nyquist_wave_damp, shore_vert_damp, water_blueprint,
    water_shader_defs,
};
pub use simulation::flood::{FLOOD_DRY_DEPTH, FloodField, FloodParams, SweFloodField};
pub use simulation::foam::{
    ObstacleField, ObstacleVolume, WaterFoamBody, sync_body_foam, sync_obstacle_foam,
};
pub use simulation::height_capture::*;
pub use simulation::obstacles::{
    OBSTACLE_BAND, OBSTACLE_GAP, OBSTACLE_MARGIN, OBSTACLE_TEXEL, OBSTACLE_TRI_MARGIN,
    ObstacleAtlas, ObstacleBody, build_obstacle_atlas,
};
pub use simulation::surface_waves::*;
pub use simulation::swe::*;
pub use simulation::wake_height::wake_height_at;
pub use simulation::{
    FieldUpdate, ScalarFieldUpload, scalar_field_image, scalar_field_matches,
    scalar_placeholder_image, terrain_field_image, write_scalar_field,
};

pub struct WaterKitPlugin;

impl Plugin for WaterKitPlugin {
    fn build(&self, app: &mut App) {
        register_water_shaders(app);

        app.add_plugins(MaterialPlugin::<WaterMaterial>::default())
            .add_plugins(PostProcessPlugin::<UnderwaterPostProcess>::default())
            .add_plugins(render::surface_prepass::WaterSurfacePrepassPlugin)
            .add_plugins(ocean::gpu_fft::GpuFftPlugin)
            .add_plugins(render::surface_wave::SurfaceWaveGpuPlugin)
            .add_plugins(render::foam_trail::FoamTrailGpuPlugin)
            .add_plugins(render::swe::SweGpuPlugin)
            .add_systems(
                Update,
                (
                    render::bind_water_placeholders,
                    render::sync_water_body_materials,
                    sync_dynamic_params_for::<WaterMaterial>,
                )
                    .chain(),
            );
    }
}

pub trait SeaBed {
    fn ground_height(&self, x: f32, z: f32) -> f32;
    fn spill_height(&self, x: f32, z: f32) -> f32;
    fn texel(&self) -> Vec2;
}

impl<T: SeaBed + ?Sized> SeaBed for std::sync::Arc<T> {
    fn ground_height(&self, x: f32, z: f32) -> f32 {
        (**self).ground_height(x, z)
    }

    fn spill_height(&self, x: f32, z: f32) -> f32 {
        (**self).spill_height(x, z)
    }

    fn texel(&self) -> Vec2 {
        (**self).texel()
    }
}

pub struct WaterPlugin;

impl Plugin for WaterPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<buoyancy::BuoyancyCorePlugin>() {
            app.add_plugins(buoyancy::BuoyancyCorePlugin);
        }
        if !app.is_plugin_added::<simulation::ripples::RippleCorePlugin>() {
            app.add_plugins(simulation::ripples::RippleCorePlugin);
        }
        if !app.is_plugin_added::<simulation::wake::WakeCorePlugin>() {
            app.add_plugins(simulation::wake::WakeCorePlugin);
        }

        app.init_resource::<SeaState>()
            .init_resource::<SeaViewer>()
            .init_resource::<SurfaceForcing>()
            .init_resource::<WaterQualityConfig>()
            .add_systems(Startup, render::setup_water_surface)
            .add_systems(
                Update,
                (
                    ocean::sync_sea_sun,
                    ocean::drive_sea_level,
                    ocean::poll_fft_bake,
                    render::mesh::sync_water_clipmap,
                    render::mesh::align_sea_ring_holes,
                    render::sync_water_params,
                    simulation::foam::sync_body_foam,
                    simulation::foam::sync_obstacle_foam,
                )
                    .chain(),
            );
    }
}
