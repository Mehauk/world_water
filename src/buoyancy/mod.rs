mod body;
mod hull;
mod solver;

use bevy::prelude::*;

pub use body::{
    BuoyancyProbe, BuoyancyWaterSamples, Buoyant, WaterPointSample, submerged_fraction,
};
pub use hull::{HullRide, settle_hulls};
pub use solver::{BodyFrame, angular_damping, apply_to};

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuoyancySystems {
    Sample,
    Apply,
}

pub struct BuoyancyCorePlugin;

impl Plugin for BuoyancyCorePlugin {
    fn build(&self, app: &mut App) {
        app.configure_sets(
            FixedUpdate,
            BuoyancySystems::Sample.before(BuoyancySystems::Apply),
        )
        .add_systems(FixedUpdate, settle_hulls.in_set(BuoyancySystems::Apply));
    }
}
