use bevy::{
    pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin},
    prelude::*,
    reflect::Reflect,
    render::render_resource::{AsBindGroup, Face, ShaderType},
    shader::ShaderRef,
};

use crate::ocean::SeaState;

pub const ROCK_WET_SHADER: &str = "embedded://world_water/shaders/water/rock_wet.wesl";

pub const ROCK_CAPILLARY_CREEP: f32 = 0.35;
pub const ROCK_WET_FEATHER: f32 = 0.25;
pub const ROCK_SEA_TIDE: f32 = 1.0;
pub const ROCK_INLAND_TIDE: f32 = 0.0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Reflect, ShaderType)]
pub struct RockWetParams {
    pub water_height: f32,
    pub still_level: f32,
    pub tide_gain: f32,
    pub creep: f32,
    pub splash_reach: f32,
    pub feather: f32,
}

#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct RockWetExt {
    #[uniform(130)]
    pub wet: RockWetParams,
}

impl Default for RockWetExt {
    fn default() -> Self {
        Self {
            wet: RockWetParams {
                water_height: f32::MIN,
                still_level: 0.0,
                tide_gain: ROCK_SEA_TIDE,
                creep: ROCK_CAPILLARY_CREEP,
                splash_reach: 0.0,
                feather: ROCK_WET_FEATHER,
            },
        }
    }
}

impl MaterialExtension for RockWetExt {
    fn fragment_shader() -> ShaderRef {
        ROCK_WET_SHADER.into()
    }

    fn enable_prepass() -> bool {
        false
    }
}

pub type RockWetMaterial = ExtendedMaterial<StandardMaterial, RockWetExt>;

pub struct RockWetPlugin;

impl Plugin for RockWetPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<RockWetMaterial>::default())
            .add_systems(Update, sync_rock_wetness);
    }
}

fn closed_shell(base: &StandardMaterial) -> StandardMaterial {
    let mut shell = base.clone();
    shell.double_sided = false;
    shell.cull_mode = Some(Face::Back);
    shell.alpha_mode = AlphaMode::Opaque;
    shell
}

pub fn rock_wet_from(
    base: &StandardMaterial,
    still_level: f32,
    tide_gain: f32,
    splash_reach: f32,
) -> RockWetMaterial {
    RockWetMaterial {
        base: closed_shell(base),
        extension: RockWetExt {
            wet: RockWetParams {
                still_level,
                tide_gain,
                splash_reach,
                ..default()
            },
        },
    }
}

pub fn wet_line(sea: &SeaState, wet: &RockWetParams) -> f32 {
    wet.still_level + (sea.sea_level - sea.base_level) * wet.tide_gain
}

pub fn sync_rock_wetness(sea: Res<SeaState>, mut materials: ResMut<Assets<RockWetMaterial>>) {
    if !sea.is_changed() {
        return;
    }
    for (_, material) in materials.iter_mut() {
        let level = wet_line(&sea, &material.extension.wet);
        if material.extension.wet.water_height != level {
            material.extension.wet.water_height = level;
        }
    }
}

