use std::collections::HashMap;

use bevy::prelude::*;

use crate::buoyancy::{BuoyancyWaterSamples, Buoyant, submerged_fraction};

const SPLASH_WET_FRACTION: f32 = 0.3;
const SPLASH_MIN_CLOSING: f32 = 0.5;
const SPLASH_MAX_CLOSING: f32 = 8.0;

#[derive(Clone, Copy, Debug)]
pub struct Splash {
    pub at: Vec2,
    pub speed: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct ProbeTrack {
    height: f32,
    surface: f32,
    wet: bool,
}

pub type ProbeTracks = HashMap<Entity, Vec<ProbeTrack>>;

pub fn hull_splash(
    history: &mut ProbeTracks,
    entity: Entity,
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    center: Vec3,
    rotation: Quat,
    dt: f32,
) -> Vec<Splash> {
    let previous = history.remove(&entity);
    let (splashes, tracks) = probe_splashes(
        buoyant,
        samples,
        center,
        rotation,
        previous.as_deref(),
        dt,
    );
    history.insert(entity, tracks);
    splashes
}

fn probe_splashes(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    center: Vec3,
    rotation: Quat,
    last: Option<&[ProbeTrack]>,
    dt: f32,
) -> (Vec<Splash>, Vec<ProbeTrack>) {
    let mut tracks = Vec::with_capacity(buoyant.probes.len());
    let mut splashes = Vec::new();
    for (index, probe) in buoyant.probes.iter().enumerate() {
        let world = probe.world_position(center, rotation);
        let surface = samples
            .samples
            .get(index)
            .and_then(|sample| sample.surface_height);
        let wet = submerged_fraction(surface, world.y, probe.radius) > SPLASH_WET_FRACTION;
        if let (Some(previous), Some(surface)) = (last.and_then(|last| last.get(index)), surface) {
            let closing =
                (((previous.height - previous.surface) - (world.y - surface)) / dt).min(SPLASH_MAX_CLOSING);
            if wet && !previous.wet && closing > SPLASH_MIN_CLOSING {
                splashes.push(Splash {
                    at: world.xz(),
                    speed: closing,
                });
            }
        }
        tracks.push(ProbeTrack {
            height: world.y,
            surface: surface.unwrap_or(world.y),
            wet,
        });
    }
    (splashes, tracks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buoyancy::BuoyancyProbe;

    fn one_probe() -> Buoyant {
        Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.4, 1.0)]).floating(0.5)
    }

    fn soaked(height: f32) -> BuoyancyWaterSamples {
        BuoyancyWaterSamples {
            samples: vec![crate::buoyancy::WaterPointSample {
                surface_height: Some(height),
                flow: Vec3::ZERO,
            }],
        }
    }

    fn slap(history: &mut ProbeTracks, from: f32, to: f32, surface: f32) -> Vec<Splash> {
        let buoyant = one_probe();
        hull_splash(
            history,
            Entity::PLACEHOLDER,
            &buoyant,
            &soaked(surface),
            Vec3::Y * from,
            Quat::IDENTITY,
            1.0,
        );
        hull_splash(
            history,
            Entity::PLACEHOLDER,
            &buoyant,
            &soaked(surface),
            Vec3::Y * to,
            Quat::IDENTITY,
            1.0,
        )
    }

    #[test]
    fn a_probe_that_slaps_the_surface_stamps_where_it_entered() {
        let mut history = ProbeTracks::default();
        let splashes = slap(&mut history, 2.0, -0.2, 0.0);
        assert_eq!(splashes.len(), 1, "the probe crossed the surface once");
        assert_eq!(splashes[0].at, Vec2::ZERO);
        assert!(splashes[0].speed > 0.0, "closing speed is positive");
    }

    #[test]
    fn a_teleported_hull_stamps_a_bounded_splash() {
        let mut history = ProbeTracks::default();
        let splashes = slap(&mut history, 200.0, -0.2, 0.0);
        assert_eq!(splashes.len(), 1, "a long fall still crosses the surface");
        assert!(
            (splashes[0].speed - SPLASH_MAX_CLOSING).abs() < 1e-4,
            "a route snap is capped, not catastrophic: {}",
            splashes[0].speed
        );
    }

    #[test]
    fn a_probe_already_wet_stamps_nothing() {
        let mut history = ProbeTracks::default();
        slap(&mut history, 2.0, -0.2, 0.0);
        let again = slap(&mut history, -0.2, -0.4, 0.0);
        assert!(again.is_empty(), "only the crossing itself splashes");
    }

    #[test]
    fn a_probe_that_settles_gently_stamps_nothing() {
        let mut history = ProbeTracks::default();
        let splashes = slap(&mut history, 0.3, 0.05, 0.0);
        assert!(
            splashes.is_empty(),
            "a soft settling is not a splash: {splashes:?}"
        );
    }

    #[test]
    fn a_probe_over_dry_ground_stamps_nothing() {
        let mut history = ProbeTracks::default();
        let buoyant = one_probe();
        hull_splash(
            &mut history,
            Entity::PLACEHOLDER,
            &buoyant,
            &BuoyancyWaterSamples::default(),
            Vec3::Y * 2.0,
            Quat::IDENTITY,
            1.0,
        );
        let splashes = hull_splash(
            &mut history,
            Entity::PLACEHOLDER,
            &buoyant,
            &BuoyancyWaterSamples::default(),
            Vec3::Y * -5.0,
            Quat::IDENTITY,
            1.0,
        );
        assert!(splashes.is_empty(), "there is no surface to hit");
    }

    #[test]
    fn a_rising_surface_closes_on_a_steady_probe() {
        let mut history = ProbeTracks::default();
        let buoyant = one_probe();
        hull_splash(
            &mut history,
            Entity::PLACEHOLDER,
            &buoyant,
            &soaked(-2.0),
            Vec3::Y * 1.0,
            Quat::IDENTITY,
            1.0,
        );
        let splashes = hull_splash(
            &mut history,
            Entity::PLACEHOLDER,
            &buoyant,
            &soaked(1.0),
            Vec3::Y * 1.0,
            Quat::IDENTITY,
            1.0,
        );
        assert_eq!(splashes.len(), 1, "a wave overtaking the hull still slaps it");
        assert!((splashes[0].speed - 3.0).abs() < 1e-4, "{}", splashes[0].speed);
    }
}
