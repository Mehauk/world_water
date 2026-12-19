use bevy::{
    asset::embedded_asset,
    pbr::MaterialPlugin,
    prelude::*,
    shader::load_shader_library,
};
use bevy_shader_kit::{PostProcessPlugin, sync_dynamic_params_for};

pub mod bodies;
pub mod buoyancy;
pub mod ocean;
pub mod query;
pub mod render;
pub mod simulation;

pub use simulation::ripples;
pub use simulation::wake;

include!("generated_shaders.rs");

pub use bodies::vt::*;
pub use bodies::{
    BodyOverrideChannels, LocalReflectionSphere, MAX_WATER_BODY_MATERIALS, OceanExclusionZone,
    WaterBodies, WaterBody, WaterBodyId, WaterBodyKind, WaterBodyMaterial, WaveSpectrumWeights,
};
pub use ocean::coast_bake::{
    CoastSample, CoastalField, CoastalGrid, bake_coastal_field, coast_swash_baked_at,
    coastal_rebake_needed,
};
pub use simulation::obstacle::{
    ObstacleField, ObstacleGrid, ObstacleMap, ObstacleSample, ObstacleShape, PlacedObstacle,
    RockSplashes, WaterObstacle, bake_obstacle_field, obstacle_bounds, obstacle_footprint,
    obstacle_spec, splash_rocks, stamp_obstacle_boundaries, sync_obstacle_materials,
};
pub use ocean::fft::*;
pub use ocean::forcing::{SurfaceForcing, gerstner_steepness_sum, gerstner_wave};
pub use ocean::hex_tiling::*;
pub use ocean::lean::*;
pub use ocean::quality::{PassBudget, WaterQuality, WaterQualityConfig, vram_bytes};
pub use ocean::{
    DyeBand, OceanConfig, SeaState, SeaViewer, coast_phase_at, coast_swash_at, sea_surface_offset,
    terrain_gradient, weather_gains, weather_strengths,
};
pub use query::{
    WaterQuery, WaterSample, beer_lambert, light_shaft_intensity, submerged_at,
};
pub use render::mesh::{Sea, SeaRing};
pub use render::prepass::*;
pub use render::surface_prepass::{WaterPrepassMirror, WaterPrepassView, WaterSurfacePrepassPlugin};
pub use render::{
    COAST_BREAK_DEPTH, COAST_CREST_SKEW, COAST_GRAVITY, COAST_LAP_DEPTH, COAST_SHOAL_FLOOR,
    COAST_SHORE_ZONE, COAST_SLOPE_CEILING, COAST_SLOPE_FLOOR, COAST_WOBBLE, FftWaterParams,
    KELVIN_SLOPE, MAX_RIPPLES, MAX_SWELLS, MAX_WAKES, MAX_WAKE_NODES, MAX_WAKE_NODES_PER_HEAD,
    MAX_WAKE_SURGES, MENISCUS_BAND_SCALE, MIN_MENISCUS_BAND, RippleSet, RippleWave, SHOAL_DEPTH, SwellSet,
    SwellWave, UnderwaterPostProcess, WakeHead, WakeNode, WakeSet, WakeSurge, WaterCaustics,
    WaterCoast, WaterDetail, WaterDye, WaterMaterial, WaterMaterialExt, WaterMaterialKey,
    WaterOptics, WaterParams, WaterSurface, WorldField, apply_body_material,
    apply_water_specialization, flip_material_flag, nyquist_wave_damp, shore_vert_damp,
    water_blueprint, water_shader_defs,
};
pub use render::rock_wet::{
    ROCK_CAPILLARY_CREEP, ROCK_INLAND_TIDE, ROCK_SEA_TIDE, ROCK_WET_FEATHER, RockWetExt,
    RockWetMaterial, RockWetParams, RockWetPlugin, rock_wet_from, sync_rock_wetness, wet_line,
};
pub use simulation::foam::{WaterFoamBody, sync_body_foam};
pub use simulation::foam_advect::{
    FOAM_SIM_SHADER_PATH, FOAM_SIM_SIZE, FOAM_SIM_TEXEL, FoamAdvectPlugin, FoamSimInputs,
    foam_origin_cell,
};
pub use simulation::particles::{
    SprayEmitter, SprayEmitters, SprayParticle, SprayPlugin, SpraySim,
};
pub use simulation::surface_waves::*;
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
            .add_plugins(render::rock_wet::RockWetPlugin)
            .add_systems(Update, sync_dynamic_params_for::<WaterMaterial>);
    }
}

pub trait SeaBed {
    fn ground_height(&self, x: f32, z: f32) -> f32;
    fn spill_height(&self, x: f32, z: f32) -> f32;
    fn texel(&self) -> Vec2;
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
        if !app.is_plugin_added::<simulation::foam_advect::FoamAdvectPlugin>() {
            app.add_plugins(simulation::foam_advect::FoamAdvectPlugin);
        }
        if !app.is_plugin_added::<simulation::particles::SprayPlugin>() {
            app.add_plugins(simulation::particles::SprayPlugin);
        }

        app.init_resource::<SeaState>()
            .init_resource::<SeaViewer>()
            .init_resource::<SurfaceForcing>()
            .init_resource::<WaterQualityConfig>()
            .init_resource::<OceanConfig>()
            .init_resource::<simulation::obstacle::ObstacleMap>()
            .init_resource::<simulation::obstacle::RockSplashes>()
            .add_systems(
                Startup,
                (ocean::apply_ocean_swells, render::setup_water_surface).chain(),
            )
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
                    simulation::obstacle::sync_obstacle_materials,
                    simulation::obstacle::splash_rocks,
                )
                    .chain(),
            );
    }
}
