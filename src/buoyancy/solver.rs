use bevy::prelude::*;

use super::body::{BuoyancyWaterSamples, Buoyant, submerged_fraction};

pub struct BodyFrame {
    pub center: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub angular_velocity: Vec3,
    pub mass: f32,
    pub gravity_scale: f32,
}

pub fn apply_to(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    frame: &BodyFrame,
    gravity: f32,
    mut push: impl FnMut(Vec3, Vec3),
) {
    if !buoyant.enabled || frame.mass <= 0.0 {
        return;
    }
    let added = added_mass(buoyant, samples, frame);
    let inertia_share = frame.mass / (frame.mass + added);
    for (probe, sample) in buoyant.probes.iter().zip(&samples.samples) {
        let at = probe.world_position(frame.center, frame.rotation);
        let fraction = submerged_fraction(sample.surface_height, at.y, probe.radius);
        if fraction <= 0.0 {
            continue;
        }
        let swept = frame.velocity + frame.angular_velocity.cross(at - frame.center);
        let share = frame.mass * probe.weight;
        let force = lift(buoyant, probe.weight, fraction, frame, gravity)
            + drag(
                buoyant,
                share * fraction,
                swept - sample.flow,
                frame.rotation,
            );
        let force = force * inertia_share;
        if force != Vec3::ZERO {
            push(at, force);
        }
    }
    let carried = Vec3::Y * (added * gravity * frame.gravity_scale * inertia_share);
    if carried != Vec3::ZERO {
        push(frame.center, carried);
    }
}

pub fn added_mass(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    frame: &BodyFrame,
) -> f32 {
    buoyant.added_mass_coefficient * displaced_fluid_mass(buoyant, samples, frame)
}

fn displaced_fluid_mass(
    buoyant: &Buoyant,
    samples: &BuoyancyWaterSamples,
    frame: &BodyFrame,
) -> f32 {
    if !buoyant.lift_enabled {
        return 0.0;
    }
    frame.mass
        * buoyant.density_ratio
        * buoyant.wetness(samples, frame.center, frame.rotation)
}

fn lift(buoyant: &Buoyant, weight: f32, fraction: f32, frame: &BodyFrame, gravity: f32) -> Vec3 {
    if !buoyant.lift_enabled {
        return Vec3::ZERO;
    }
    Vec3::Y
        * (frame.mass * gravity * frame.gravity_scale * buoyant.density_ratio * weight * fraction)
}

fn drag(buoyant: &Buoyant, mass: f32, relative: Vec3, rotation: Quat) -> Vec3 {
    let local = rotation.inverse() * relative;
    let slowed = buoyant.linear_drag * local + buoyant.quadratic_drag * local.abs() * local;
    -(rotation * slowed) * mass
}

pub fn angular_damping(buoyant: &Buoyant, wetness: f32, spin: Vec3) -> Vec3 {
    -spin * (buoyant.angular_drag * wetness)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buoyancy::body::{BuoyancyProbe, WaterPointSample};

    fn frame(mass: f32) -> BodyFrame {
        BodyFrame {
            center: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            angular_velocity: Vec3::ZERO,
            mass,
            gravity_scale: 1.0,
        }
    }

    fn soaked(height: f32, count: usize) -> BuoyancyWaterSamples {
        BuoyancyWaterSamples {
            samples: vec![
                WaterPointSample {
                    surface_height: Some(height),
                    flow: Vec3::ZERO,
                };
                count
            ],
        }
    }

    fn pushes(
        buoyant: &Buoyant,
        samples: &BuoyancyWaterSamples,
        frame: &BodyFrame,
    ) -> Vec<(Vec3, Vec3)> {
        let mut found = Vec::new();
        apply_to(buoyant, samples, frame, GRAVITY, |at, force| {
            found.push((at, force));
        });
        found
    }

    fn net_force(buoyant: &Buoyant, samples: &BuoyancyWaterSamples, frame: &BodyFrame) -> Vec3 {
        pushes(buoyant, samples, frame)
            .iter()
            .map(|(_, force)| *force)
            .sum()
    }

    const WEIGHT: f32 = 2.0;
    const GRAVITY: f32 = 9.81;

    fn ballasted(mut buoyant: Buoyant) -> Buoyant {
        buoyant.lift_enabled = false;
        buoyant
    }

    #[test]
    fn a_neutrally_buoyant_body_hovers_fully_under() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(1.0);
        let soaked = soaked(10.0, 1);
        let force = net_force(&buoyant, &soaked, &frame(WEIGHT));
        let weight = WEIGHT * GRAVITY;
        assert!(
            (force.y - weight).abs() < 1e-3,
            "displaced water weighs exactly what the body does"
        );
    }

    #[test]
    fn a_light_body_rides_until_the_lift_matches_its_weight() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(2.0);
        let half_in = soaked(0.0, 1);
        let force = net_force(&buoyant, &half_in, &frame(WEIGHT));
        assert!(
            (force.y - WEIGHT * GRAVITY).abs() < 1e-3,
            "half submerged at twice the lift balances weight"
        );

        let deep = soaked(10.0, 1);
        assert!(net_force(&buoyant, &deep, &frame(WEIGHT)).y > WEIGHT * GRAVITY);
    }

    #[test]
    fn a_heavy_body_never_lifts_enough_to_float() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(0.5);
        let force = net_force(&buoyant, &soaked(10.0, 1), &frame(WEIGHT));
        assert!(force.y < WEIGHT * GRAVITY, "it sinks, just slowly");
        assert!(force.y > 0.0, "and it still feels something");
    }

    #[test]
    fn lift_follows_the_gravity_scale_and_stays_sane_at_zero() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(1.5);
        let soaked = soaked(10.0, 1);
        let mut heavy = frame(WEIGHT);
        heavy.gravity_scale = 3.0;
        let mut gentle = frame(WEIGHT);
        gentle.gravity_scale = 1.0;
        let ratio = net_force(&buoyant, &soaked, &heavy).y / net_force(&buoyant, &soaked, &gentle).y;
        assert!(
            (ratio - 3.0).abs() < 1e-3,
            "triple the gravity is triple the lift, got {ratio}"
        );

        let mut weightless = frame(WEIGHT);
        weightless.gravity_scale = 0.0;
        assert!(
            pushes(&buoyant, &soaked, &weightless).is_empty(),
            "no gravity means nothing to displace against"
        );
    }

    #[test]
    fn a_dry_probe_pushes_nothing() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24);
        assert!(pushes(&buoyant, &soaked(f32::NEG_INFINITY, 2), &frame(WEIGHT)).is_empty());
    }

    #[test]
    fn an_off_centre_probe_rights_the_hull() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::X * 1.0, 0.5, 1.0)]).floating(1.0);
        let (at, force) = pushes(&buoyant, &soaked(10.0, 1), &frame(WEIGHT))[0];
        assert_eq!(at.x, 1.0, "the lift is applied off to the side");
        assert_eq!(force.x, 0.0);
        assert!(
            force.y > 0.0,
            "so the roll it corrects comes from the lever arm"
        );
    }

    #[test]
    fn drag_fights_the_water_not_the_air() {
        let buoyant = ballasted(Buoyant::capsule(0.45, 0.9, 1.24));
        let mut moving = frame(WEIGHT);
        moving.velocity = Vec3::X * 4.0;
        let dragged = pushes(&buoyant, &soaked(10.0, 2), &moving);
        assert!(!dragged.is_empty());
        for (_, force) in &dragged {
            assert!(force.x < 0.0, "drag opposes the run");
            assert!(
                force.y.abs() < 1e-6,
                "sideways motion makes no vertical drag"
            );
        }

        let still = pushes(&buoyant, &soaked(10.0, 2), &frame(WEIGHT));
        assert!(still.is_empty(), "nothing to fight when nothing moves");
    }

    #[test]
    fn drag_bites_harder_the_faster_you_go() {
        let buoyant = ballasted(Buoyant::capsule(0.45, 0.9, 1.24));
        let total_drag = |speed: f32| {
            let mut moving = frame(WEIGHT);
            moving.velocity = Vec3::X * speed;
            pushes(&buoyant, &soaked(10.0, 2), &moving)
                .iter()
                .map(|(_, force)| -force.x)
                .sum::<f32>()
        };
        let crawl = total_drag(1.0);
        let run = total_drag(4.0);
        assert!(run > crawl * 3.0, "quadratic drag outruns the speed");
    }

    #[test]
    fn splitting_a_hull_into_more_probes_changes_nothing() {
        let one = ballasted(Buoyant::with_probes(vec![BuoyancyProbe::new(
            Vec3::ZERO,
            0.45,
            1.0,
        )]));
        let two = ballasted(Buoyant::with_probes(vec![
            BuoyancyProbe::new(Vec3::X, 0.45, 0.5),
            BuoyancyProbe::new(Vec3::NEG_X, 0.45, 0.5),
        ]));
        let mut moving = frame(WEIGHT);
        moving.velocity = Vec3::Z * 3.0;
        let whole = pushes(&one, &soaked(10.0, 1), &moving)
            .iter()
            .map(|(_, force)| *force)
            .sum::<Vec3>();
        let carved = pushes(&two, &soaked(10.0, 2), &moving)
            .iter()
            .map(|(_, force)| *force)
            .sum::<Vec3>();
        assert!(
            (whole - carved).length() < 1e-4,
            "{whole} against {carved}: probe count is a detail, not a tuning knob"
        );
    }

    #[test]
    fn a_current_carries_the_body_it_flows_past() {
        let buoyant = ballasted(Buoyant::capsule(0.45, 0.9, 1.24));
        let samples = BuoyancyWaterSamples {
            samples: vec![
                WaterPointSample {
                    surface_height: Some(10.0),
                    flow: Vec3::X * 2.0,
                };
                2
            ],
        };
        let carried = pushes(&buoyant, &samples, &frame(WEIGHT));
        assert!(
            carried.iter().all(|(_, force)| force.x > 0.0),
            "still water flowing east pushes the body east"
        );
    }

    #[test]
    fn drag_survives_lift_being_switched_off() {
        let buoyant = ballasted(Buoyant::capsule(0.45, 0.9, 1.24));
        let mut moving = frame(WEIGHT);
        moving.velocity = Vec3::X * 3.0;
        assert!(!pushes(&buoyant, &soaked(10.0, 2), &moving).is_empty());
    }

    #[test]
    fn a_disabled_body_is_left_to_the_ground() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24).ashore();
        assert!(pushes(&buoyant, &soaked(10.0, 2), &frame(WEIGHT)).is_empty());
    }

    #[test]
    fn an_infinite_mass_is_not_moved() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24);
        assert!(pushes(&buoyant, &soaked(10.0, 2), &frame(0.0)).is_empty());
    }

    #[test]
    fn added_mass_scales_with_the_water_actually_displaced() {
        let buoyant =
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(2.0);
        let body = frame(WEIGHT);
        assert_eq!(
            added_mass(&buoyant, &soaked(f32::NEG_INFINITY, 1), &body),
            0.0,
            "a dry hull carries no water along"
        );
        assert_eq!(
            added_mass(&ballasted(Buoyant::capsule(0.45, 0.9, 1.7)), &soaked(10.0, 2), &body),
            0.0,
            "a drowned hull displaces nothing this solver can see"
        );

        let half = added_mass(&buoyant, &soaked(0.0, 1), &body);
        let deep = added_mass(&buoyant, &soaked(10.0, 1), &body);
        assert!(half < deep, "deeper means more water to move");
        assert!(
            (deep - WEIGHT * 2.0 * 0.5).abs() < 1e-6,
            "the coefficient times the displaced water, got {deep}"
        );
    }

    #[test]
    fn added_mass_resists_a_shove_without_stealing_the_float() {
        let floater = || {
            Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)]).floating(2.0)
        };
        let soaked = soaked(10.0, 1);
        let body = frame(WEIGHT);
        let bare = net_force(&floater().with_added_mass(0.0), &soaked, &body);
        let loaded = net_force(&floater(), &soaked, &body);
        assert!(
            loaded.y < bare.y,
            "the water the hull must accelerate resists the shove"
        );
        assert!(loaded.y > WEIGHT * GRAVITY, "and it still floats");
    }

    #[test]
    fn added_mass_leaves_the_waterline_exactly_where_it_was() {
        let rest = |coefficient: f32| {
            let buoyant = Buoyant::capsule(0.45, 0.9, 1.7)
                .with_drag(Vec3::new(0.9, 4.0, 0.9), Vec3::splat(0.15), 3.0)
                .with_added_mass(coefficient);
            let mass = 0.8;
            let mut body = frame(mass);
            let mut velocity = 0.0;
            let dt = 1.0 / 60.0;
            for _ in 0..600 {
                body.velocity = Vec3::Y * velocity;
                let mut accel = Vec3::ZERO;
                for (_, force) in pushes(&buoyant, &soaked(0.0, buoyant.probes.len()), &body) {
                    accel += force / mass;
                }
                accel.y -= GRAVITY;
                velocity += accel.y * dt;
                body.center.y += velocity * dt;
            }
            body.center.y
        };
        let bare = rest(0.0);
        let loaded = rest(0.5);
        assert!(
            (bare - loaded).abs() < 0.02,
            "carried water changes how hard the hull is to move, not where it floats: {bare} against {loaded}"
        );
    }

    #[test]
    fn angular_damping_only_opposes_spin() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24);
        let spin = Vec3::Y * 2.0;
        let damped = angular_damping(&buoyant, 1.0, spin);
        assert!(damped.y < 0.0);
        assert_eq!(angular_damping(&buoyant, 0.0, spin), Vec3::ZERO);
    }

    #[test]
    fn a_floating_body_settles_on_the_surface() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.7).with_drag(
            Vec3::new(0.9, 4.0, 0.9),
            Vec3::splat(0.15),
            3.0,
        );
        let mass = 0.8;
        let surface = 0.0;
        let mut body = frame(mass);
        let mut velocity = 0.0;
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let samples = soaked(surface, buoyant.probes.len());
            body.velocity = Vec3::Y * velocity;
            let mut accel = Vec3::ZERO;
            for (_, force) in pushes(&buoyant, &samples, &body) {
                accel += force / mass;
            }
            accel.y -= GRAVITY;
            velocity += accel.y * dt;
            body.center.y += velocity * dt;
        }
        let depth = surface - (body.center.y - 0.9);
        assert!(
            (depth - 1.31).abs() < 0.1,
            "the chest probe finds the waterline, got depth {depth}"
        );
        assert!(velocity.abs() < 0.05, "and stops bobbing, at {velocity}");
    }

    #[test]
    fn a_crate_dropped_on_calm_water_rides_it_without_spinning() {
        let buoyant = Buoyant::box_pontoons(Vec3::splat(0.3), 1.7);
        let mass = 0.027;
        let inertia = 4.05e-4;
        let dt = 1.0 / 60.0;
        let mut height = 0.5;
        let mut climb = 0.0;
        let mut roll = 0.0;
        let mut spin = 0.0;
        for _ in 0..600 {
            let rotation = Quat::from_rotation_x(roll);
            let body = BodyFrame {
                center: Vec3::new(0.0, height, 0.0),
                rotation,
                velocity: Vec3::new(0.0, climb, 0.0),
                angular_velocity: Vec3::X * spin,
                mass,
                gravity_scale: 1.0,
            };
            let mut force = Vec3::ZERO;
            let mut roll_torque = 0.0;
            for (at, push) in pushes(&buoyant, &soaked(0.0, buoyant.probes.len()), &body) {
                force += push;
                roll_torque += (at - body.center).cross(push).x;
            }
            climb += (force.y / mass - GRAVITY) * dt;
            height += climb * dt;
            spin += roll_torque / inertia * dt;
            roll += spin * dt;
        }
        assert!(
            spin.abs() < 1.0,
            "a crate on flat water has nothing to roll on, got {spin} rad/s"
        );
        assert!(height > -0.5, "and it stays on the surface, got {height}");
    }

    #[test]
    fn a_ballasted_body_sinks_to_a_sensible_terminal_speed() {
        let buoyant = ballasted(Buoyant::capsule(0.45, 0.9, 1.7)).with_drag(
            Vec3::new(0.9, 4.0, 0.9),
            Vec3::splat(0.15),
            3.0,
        );
        let mass = 0.8;
        let mut body = frame(mass);
        let mut velocity = 0.0;
        let dt = 1.0 / 60.0;
        for _ in 0..600 {
            let samples = soaked(100.0, buoyant.probes.len());
            body.velocity = Vec3::Y * velocity;
            let mut accel = Vec3::ZERO;
            for (_, force) in pushes(&buoyant, &samples, &body) {
                accel += force / mass;
            }
            accel.y -= GRAVITY;
            velocity += accel.y * dt;
            body.center.y += velocity * dt;
        }
        assert!(
            velocity > -3.0 && velocity < -1.5,
            "a drowned body drifts down at {velocity} m/s, not down a mine shaft"
        );
    }
}
