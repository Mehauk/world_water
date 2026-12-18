use bevy::prelude::*;

use super::{BuoyancyWaterSamples, Buoyant};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HullSpringConfig {
    pub float_stiffness: f32,
    pub float_damping: f32,
    pub pitch_stiffness: f32,
    pub pitch_damping: f32,
    pub roll_stiffness: f32,
    pub roll_damping: f32,
    pub slope_clamp: f32,
}

impl Default for HullSpringConfig {
    fn default() -> Self {
        Self {
            float_stiffness: 14.0,
            float_damping: 4.0,
            pitch_stiffness: 8.0,
            pitch_damping: 2.0,
            roll_stiffness: 9.0,
            roll_damping: 1.5,
            slope_clamp: 0.35,
        }
    }
}

#[derive(Component)]
pub struct HullRide {
    pub height: f32,
    pub rise: f32,
    pub pitch: f32,
    pub pitch_rate: f32,
    pub roll: f32,
    pub roll_rate: f32,
    pub dry_level: f32,
    pub helm_trim: f32,
    pub helm_heel: f32,
    pub spring: HullSpringConfig,
}

impl Default for HullRide {
    fn default() -> Self {
        Self {
            height: f32::NEG_INFINITY,
            rise: 0.0,
            pitch: 0.0,
            pitch_rate: 0.0,
            roll: 0.0,
            roll_rate: 0.0,
            dry_level: 0.0,
            helm_trim: 0.0,
            helm_heel: 0.0,
            spring: HullSpringConfig::default(),
        }
    }
}

fn spring(
    value: f32,
    velocity: f32,
    target: f32,
    dt: f32,
    stiffness: f32,
    damping: f32,
) -> (f32, f32) {
    if !value.is_finite() || !target.is_finite() {
        return (target, 0.0);
    }
    let accel = stiffness * (target - value) - damping * velocity;
    let velocity = velocity + accel * dt;
    (value + velocity * dt, velocity)
}

fn slope(rise: f32, run: f32, clamp: f32) -> f32 {
    if run <= 0.0 {
        return 0.0;
    }
    (rise / run).clamp(-clamp, clamp)
}

fn surface_of(samples: &BuoyancyWaterSamples, index: usize, dry_level: f32) -> f32 {
    samples
        .samples
        .get(index)
        .and_then(|sample| sample.surface_height)
        .unwrap_or(dry_level)
}

fn float_height(buoyant: &Buoyant, samples: &BuoyancyWaterSamples, dry_level: f32) -> f32 {
    buoyant
        .probes
        .iter()
        .enumerate()
        .map(|(index, probe)| probe.weight * surface_of(samples, index, dry_level))
        .sum()
}

fn extreme_surfaces(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    dry_level: f32,
    axis: usize,
) -> (f32, f32, f32) {
    let mut low = (f32::INFINITY, 0.0);
    let mut high = (f32::NEG_INFINITY, 0.0);
    for (index, probe) in buoyant.probes.iter().enumerate() {
        let offset = probe.local_offset[axis];
        if offset < low.0 {
            low = (offset, surface_of(samples, index, dry_level));
        }
        if offset > high.0 {
            high = (offset, surface_of(samples, index, dry_level));
        }
    }
    (low.1, high.1, high.0 - low.0)
}

fn hull_tilt(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    dry_level: f32,
    clamp: f32,
) -> (f32, f32) {
    let (stern, bow, fore_aft) = extreme_surfaces(buoyant, samples, dry_level, 2);
    let (port, starboard, athwart) = extreme_surfaces(buoyant, samples, dry_level, 0);
    (
        slope(stern - bow, fore_aft, clamp),
        slope(starboard - port, athwart, clamp),
    )
}

pub fn settle_hulls(
    time: Res<Time>,
    mut hulls: Query<(
        &Buoyant,
        &BuoyancyWaterSamples,
        &mut HullRide,
        &mut Transform,
    )>,
) {
    let dt = time.delta_secs();
    for (buoyant, samples, mut ride, mut transform) in &mut hulls {
        if !buoyant.enabled || dt <= 0.0 {
            continue;
        }
        let spring_config = ride.spring;
        let (height, rise) = spring(
            ride.height,
            ride.rise,
            float_height(buoyant, samples, ride.dry_level),
            dt,
            spring_config.float_stiffness,
            spring_config.float_damping,
        );
        let (wanted_pitch, wanted_roll) =
            hull_tilt(buoyant, samples, ride.dry_level, spring_config.slope_clamp);
        let (pitch, pitch_rate) = spring(
            ride.pitch,
            ride.pitch_rate,
            wanted_pitch + ride.helm_trim,
            dt,
            spring_config.pitch_stiffness,
            spring_config.pitch_damping,
        );
        let (roll, roll_rate) = spring(
            ride.roll,
            ride.roll_rate,
            wanted_roll + ride.helm_heel,
            dt,
            spring_config.roll_stiffness,
            spring_config.roll_damping,
        );
        ride.height = height;
        ride.rise = rise;
        ride.pitch = pitch;
        ride.pitch_rate = pitch_rate;
        ride.roll = roll;
        ride.roll_rate = roll_rate;

        let yaw = transform.rotation.to_euler(EulerRot::YXZ).0;
        transform.translation.y = height;
        transform.rotation =
            Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch) * Quat::from_rotation_z(roll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buoyancy::BuoyancyProbe;
    use crate::buoyancy::WaterPointSample;

    fn hull_handed(
        bow: f32,
        stern: f32,
        starboard: f32,
        port: f32,
    ) -> (Buoyant, BuoyancyWaterSamples) {
        let buoyant = Buoyant::with_probes(vec![
            BuoyancyProbe::new(Vec3::ZERO, 0.6, 0.4),
            BuoyancyProbe::new(Vec3::new(0.0, 0.0, 7.0), 0.6, 0.15),
            BuoyancyProbe::new(Vec3::new(0.0, 0.0, -7.0), 0.6, 0.15),
            BuoyancyProbe::new(Vec3::new(1.7, 0.0, 0.0), 0.6, 0.15),
            BuoyancyProbe::new(Vec3::new(-1.7, 0.0, 0.0), 0.6, 0.15),
        ]);
        let surfaces = [0.0, bow, stern, starboard, port];
        let samples = BuoyancyWaterSamples {
            samples: surfaces
                .iter()
                .map(|height| WaterPointSample {
                    surface_height: Some(*height),
                    flow: Vec3::ZERO,
                })
                .collect(),
        };
        (buoyant, samples)
    }

    #[test]
    fn a_boat_settles_onto_the_water_it_rides() {
        let config = HullSpringConfig::default();
        let (ride, velocity) = spring(
            f32::NEG_INFINITY,
            0.0,
            0.4,
            0.016,
            config.float_stiffness,
            config.float_damping,
        );
        assert_eq!(
            (ride, velocity),
            (0.4, 0.0),
            "first contact snaps to the surface"
        );

        let mut ride = -1.0;
        let mut velocity = 0.0;
        for _ in 0..600 {
            (ride, velocity) = spring(
                ride,
                velocity,
                0.4,
                1.0 / 60.0,
                config.float_stiffness,
                config.float_damping,
            );
        }
        assert!(
            (ride - 0.4).abs() < 1e-2,
            "the spring settles on the surface"
        );
        assert!(velocity.abs() < 1e-2, "and stops bouncing");
    }

    #[test]
    fn a_swell_lays_the_hull_over_and_lets_it_up_again() {
        let config = HullSpringConfig::default();
        let mut roll = 0.0;
        let mut velocity = 0.0;
        let mut peak: f32 = 0.0;
        for _ in 0..600 {
            (roll, velocity) = spring(
                roll,
                velocity,
                0.2,
                1.0 / 60.0,
                config.roll_stiffness,
                config.roll_damping,
            );
            peak = peak.max(roll);
        }
        assert!(
            peak > 0.2,
            "the hull rolls past the slope it is handed, got {peak}"
        );
        assert!((roll - 0.2).abs() < 1e-2, "and settles on it, got {roll}");
        assert!(velocity.abs() < 1e-2, "without ringing");
    }

    #[test]
    fn a_hull_does_not_snap_to_the_first_wave() {
        let config = HullSpringConfig::default();
        let (roll, _) = spring(
            0.0,
            0.0,
            0.3,
            1.0 / 60.0,
            config.roll_stiffness,
            config.roll_damping,
        );
        assert!(
            roll < 0.03,
            "one frame of swell barely moves the hull, got {roll}"
        );
    }

    #[test]
    fn a_stiff_spring_survives_a_frame_rate_stall() {
        let mut value = 1.0;
        let mut velocity = 0.0;
        for _ in 0..600 {
            (value, velocity) = spring(value, velocity, 0.0, 0.12, 100.0, 0.2);
            assert!(value.is_finite() && velocity.is_finite(), "the ride diverges");
        }
        assert!(
            value.abs() < 1.0,
            "a stalled frame sheds energy instead of banking it, got {value}"
        );
    }

    #[test]
    fn a_dry_waterline_never_poisons_the_hull() {
        let config = HullSpringConfig::default();
        let (roll, velocity) = spring(
            0.0,
            0.0,
            f32::NAN,
            1.0 / 60.0,
            config.roll_stiffness,
            config.roll_damping,
        );
        assert!(roll.is_nan(), "there is nothing to lean on yet");
        let (roll, _) = spring(
            roll,
            velocity,
            0.1,
            1.0 / 60.0,
            config.roll_stiffness,
            config.roll_damping,
        );
        assert!(
            (roll - 0.1).abs() < 1e-5,
            "and it recovers the moment the water comes back, got {roll}"
        );
    }

    #[test]
    fn a_rising_bow_lifts_the_nose() {
        let clamp = HullSpringConfig::default().slope_clamp;
        let (buoyant, samples) = hull_handed(0.5, -0.5, 0.0, 0.0);
        let (pitch, _) = hull_tilt(&buoyant, &samples, 0.0, clamp);
        assert!(pitch < 0.0, "water under the bow raises it");

        let (buoyant, samples) = hull_handed(0.0, 0.0, 0.4, 0.0);
        let (_, roll) = hull_tilt(&buoyant, &samples, 0.0, clamp);
        assert!(roll > 0.0, "water under starboard lifts starboard");
    }

    #[test]
    fn absurd_slopes_are_clamped() {
        let clamp = HullSpringConfig::default().slope_clamp;
        let (buoyant, samples) = hull_handed(1000.0, -1000.0, 0.0, 0.0);
        let (pitch, _) = hull_tilt(&buoyant, &samples, 0.0, clamp);
        assert!(pitch.abs() <= clamp);
    }

    #[test]
    fn a_flat_sea_hands_the_hull_a_level_ride() {
        let (buoyant, mut samples) = hull_handed(0.3, 0.3, 0.3, 0.3);
        for sample in &mut samples.samples {
            sample.surface_height = Some(0.3);
        }
        assert!((float_height(&buoyant, &samples, 0.0) - 0.3).abs() < 1e-6);
        let clamp = HullSpringConfig::default().slope_clamp;
        let (pitch, roll) = hull_tilt(&buoyant, &samples, 0.0, clamp);
        assert_eq!((pitch, roll), (0.0, 0.0));
    }

    #[test]
    fn a_dry_hull_keeps_the_dry_level() {
        let buoyant = Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.6, 1.0)]);
        let samples = BuoyancyWaterSamples::default();
        assert_eq!(float_height(&buoyant, &samples, -0.1), -0.1);
    }

    #[test]
    fn the_helm_leans_the_hull_on_top_of_the_sea() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(16),
            ))
            .add_systems(FixedUpdate, settle_hulls);
        let (buoyant, samples) = hull_handed(0.0, 0.0, 0.0, 0.0);
        let hull = app
            .world_mut()
            .spawn((
                buoyant,
                samples,
                HullRide {
                    helm_trim: -0.1,
                    helm_heel: 0.2,
                    ..default()
                },
                Transform::default(),
            ))
            .id();
        for _ in 0..600 {
            app.update();
        }

        let ride = app.world().get::<HullRide>(hull).unwrap();
        assert!(
            (ride.pitch + 0.1).abs() < 1e-2 && (ride.roll - 0.2).abs() < 1e-2,
            "the helm's own lean settles in beside the water's: {:?}",
            (ride.pitch, ride.roll)
        );
    }

    #[test]
    fn the_hull_keeps_the_yaw_it_was_handed() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(16),
            ))
            .add_systems(FixedUpdate, settle_hulls);
        let (buoyant, samples) = hull_handed(0.0, 0.0, 0.0, 0.0);
        let hull = app
            .world_mut()
            .spawn((
                buoyant,
                samples,
                HullRide::default(),
                Transform {
                    rotation: Quat::from_rotation_y(1.0),
                    ..default()
                },
            ))
            .id();
        for _ in 0..600 {
            app.update();
        }

        let transform = app.world().get::<Transform>(hull).unwrap();
        assert!(
            transform.translation.y.abs() < 1e-2,
            "settled on the flat sea"
        );
        let (yaw, pitch, roll) = transform.rotation.to_euler(EulerRot::YXZ);
        assert!(
            (yaw - 1.0).abs() < 1e-4,
            "the helm's heading survives the springs"
        );
        assert!(
            pitch.abs() < 1e-4 && roll.abs() < 1e-4,
            "and the hull sits level"
        );
    }
}
