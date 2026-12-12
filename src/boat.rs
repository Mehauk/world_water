use std::f32::consts::TAU;

use bevy::prelude::*;
use bevy_splines::{SampledSpline, SplineSpec};

pub const MODEL_SCALE: f32 = 0.35;
pub const HULL_LENGTH: f32 = 14.0;
pub const HULL_BEAM: f32 = 3.4;

const CIRCUIT_HALF: f32 = 180.0;
const CIRCUIT_BULGE: f32 = 0.4;
const CIRCUIT_KNOTS: usize = 32;

pub struct BoatPlugin;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum BoatSystems {
    Sail,
}

impl Plugin for BoatPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<BoatFleet>()
            .insert_resource(PatrolRoute::circuit())
            .add_systems(Startup, spawn_fleet)
            .add_systems(Update, sail_fleet.in_set(BoatSystems::Sail));
    }
}

#[derive(Resource)]
pub struct BoatFleet {
    pub enabled: bool,
    pub speed: f32,
}

impl Default for BoatFleet {
    fn default() -> Self {
        Self {
            enabled: true,
            speed: 6.0,
        }
    }
}

#[derive(Resource)]
struct PatrolRoute(SampledSpline);

impl PatrolRoute {
    fn circuit() -> Self {
        let knots: Vec<Vec3> = (0..CIRCUIT_KNOTS)
            .map(|index| {
                let theta = index as f32 * TAU / CIRCUIT_KNOTS as f32;
                let bend = |unit: f32| {
                    if unit.abs() < 1.0e-6 {
                        0.0
                    } else {
                        CIRCUIT_HALF * unit.signum() * unit.abs().powf(CIRCUIT_BULGE)
                    }
                };
                Vec3::new(bend(theta.cos()), 0.0, bend(theta.sin()))
            })
            .collect();
        Self(
            SampledSpline::from_spec(&SplineSpec::new(knots).closed())
                .expect("the patrol circuit has enough knots to compile"),
        )
    }
}

#[derive(Component, Default)]
pub struct Boat {
    pub course: f32,
    pub heading: f32,
    pub position: Vec2,
}

pub fn hull_probes() -> [Vec3; 5] {
    [
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, HULL_LENGTH * 0.5),
        Vec3::new(0.0, 0.0, -HULL_LENGTH * 0.5),
        Vec3::new(HULL_BEAM * 0.5, 0.0, 0.0),
        Vec3::new(-HULL_BEAM * 0.5, 0.0, 0.0),
    ]
}

fn spawn_fleet(mut commands: Commands, asset_server: Res<AssetServer>, route: Res<PatrolRoute>) {
    let scene = asset_server.load(
        GltfAssetLabel::Scene(0).from_asset("models/ship_pinnace/ship_pinnace_1k.gltf"),
    );
    let start = route.0.sample_at_distance(0.0);
    let mut boat = Boat::default();
    boat.position = start.position.xz();
    boat.heading = start.tangent.x.atan2(start.tangent.z);
    commands.spawn((
        boat,
        WorldAssetRoot(scene),
        Visibility::default(),
        Name::new("Ship Pinnace"),
        Transform::from_xyz(start.position.x, 0.0, start.position.z)
            .with_scale(Vec3::splat(MODEL_SCALE)),
    ));
}

fn sail_fleet(
    time: Res<Time>,
    fleet: Res<BoatFleet>,
    route: Res<PatrolRoute>,
    mut boats: Query<(&mut Boat, &mut Visibility, &mut Transform)>,
) {
    let dt = time.delta_secs();
    for (mut boat, mut visibility, mut transform) in &mut boats {
        *visibility = if fleet.enabled {
            Visibility::Visible
        } else {
            Visibility::Hidden
        };
        if !fleet.enabled || dt <= 0.0 {
            continue;
        }

        boat.course = route.0.wrap_distance(boat.course + fleet.speed * dt);
        let sample = route.0.sample_at_distance(boat.course);
        boat.heading = sample.tangent.x.atan2(sample.tangent.z);
        boat.position = sample.position.xz();
        transform.translation.x = boat.position.x;
        transform.translation.z = boat.position.y;
        transform.rotation = Quat::from_rotation_y(boat.heading);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> PatrolRoute {
        PatrolRoute::circuit()
    }

    #[test]
    fn the_circuit_closes_on_itself() {
        let route = route();
        let lap = route.0.total_length();
        let start = route.0.sample_at_distance(0.0);
        let end = route.0.sample_at_distance(lap);
        assert!(start.position.distance(end.position) < 1e-3);
    }

    #[test]
    fn the_circuit_hugs_the_square_circuit() {
        let route = route();
        let lap = route.0.total_length();
        for fraction in [0.0, 0.25, 0.5, 0.75] {
            let point = route.0.sample_at_distance(fraction * lap).position;
            assert!(
                point.x.abs().max(point.z.abs()) > 170.0,
                "cardinals sit on the rim"
            );
        }
        for fraction in [0.125, 0.375, 0.625, 0.875] {
            let point = route.0.sample_at_distance(fraction * lap).position;
            assert!(
                point.x.abs() > 150.0 && point.z.abs() > 150.0,
                "diagonals stay off the island"
            );
        }
    }

    #[test]
    fn the_heading_follows_the_path() {
        let route = route();
        let lap = route.0.total_length();
        let here = route.0.sample_at_distance(0.1 * lap);
        let ahead = route.0.sample_at_distance(0.1 * lap + 2.0);
        let heading = here.tangent.x.atan2(here.tangent.z);
        let forward = Vec2::new(heading.sin(), heading.cos());
        let chord = (ahead.position - here.position).xz().normalize();
        assert!(forward.dot(chord) > 0.99, "the bow points along the course");
    }

    #[test]
    fn stepping_advances_by_the_distance_travelled() {
        let route = route();
        let lap = route.0.total_length();
        let start = route.0.sample_at_distance(0.0).position;
        let advanced = route.0.sample_at_distance(5.0).position;
        let travelled = start.distance(advanced);
        assert!(
            travelled > 4.5 && travelled <= 5.0 + 1e-3,
            "the chord tracks the arc, got {travelled}"
        );

        let wrapped = route.0.wrap_distance(lap - 1.0 + 2.0);
        assert!((wrapped - 1.0).abs() < 1e-3, "the course wraps at the end of the lap");
    }

    #[test]
    fn the_hull_is_probed_at_its_four_extremes() {
        let [center, bow, stern, starboard, port] = hull_probes();
        assert_eq!(center, Vec3::ZERO);
        assert!(
            (bow - stern).length() > HULL_LENGTH * 0.9,
            "the fore-and-aft probes span the hull"
        );
        assert!(
            (starboard - port).length() > HULL_BEAM * 0.9,
            "the athwart probes span the beam"
        );
        assert!(bow.z > 0.0 && stern.z < 0.0, "the bow sits forward");
        assert!(starboard.x > 0.0 && port.x < 0.0, "starboard sits to starboard");
        for probe in hull_probes() {
            assert_eq!(probe.y, 0.0, "every probe rides the keel line");
        }
    }

    #[test]
    fn a_heading_turns_the_hull_with_its_probes() {
        let heading = std::f32::consts::FRAC_PI_2;
        let rotation = Quat::from_rotation_y(heading);
        let [_, bow, _, starboard, _] = hull_probes();
        let forward = rotation * bow;
        let athwart = rotation * starboard;
        assert!(forward.x.abs() > HULL_LENGTH * 0.49 && forward.z.abs() < 1e-3);
        assert!(athwart.x.abs() < 1e-3 && athwart.z < 0.0, "a quarter turn puts starboard aft");
    }
}
