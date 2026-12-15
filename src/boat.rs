use std::f32::consts::TAU;

use bevy::mesh::VertexAttributeValues;
use bevy::pbr::StandardMaterial;
use bevy::prelude::*;
use bevy_splines::{SampledSpline, SplineSpec};
use bevy_shader_kit::{GpuBakeSdfRequest, SdfBakeQueue, SdfVolume, uninit_sdf_image};

use crate::SeaState;
use crate::buoyancy::{
    BuoyancyProbe, BuoyancySystems, BuoyancyWaterSamples, Buoyant, HullRide,
};
use crate::simulation::foam::WaterFoamBody;

pub const MODEL_SCALE: f32 = 0.35;
pub const HULL_LENGTH: f32 = 14.0;
pub const HULL_BEAM: f32 = 3.4;
pub const HULL_FOAM_TEXEL: f32 = 0.2;

const HULL_FOAM_MARGIN: f32 = 0.5;
const HULL_FOAM_BAND: Vec2 = Vec2::new(-1.8, 2.6);
const MAX_HULL_FOAM_TEXELS: usize = 768 * 1024;

const CIRCUIT_HALF: f32 = 180.0;
const CIRCUIT_WEST_HALF: f32 = 230.0;
const CIRCUIT_BULGE: f32 = 0.4;
const CIRCUIT_KNOTS: usize = 32;
const HULL_DRAFT: f32 = 0.6;
const HULL_WEIGHTS: [f32; 5] = [0.4, 0.15, 0.15, 0.15, 0.15];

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
            .add_observer(float_hull)
            .add_systems(
                FixedUpdate,
                (
                    sail_fleet
                        .in_set(BoatSystems::Sail)
                        .before(BuoyancySystems::Sample),
                    moor_the_fleet.before(BuoyancySystems::Sample),
                ),
            )
            .add_systems(Update, (fit_ship_models, bake_hull_foam).chain());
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
        Self(patrol_circuit())
    }
}

pub fn patrol_circuit() -> SampledSpline {
    let knots: Vec<Vec3> = (0..CIRCUIT_KNOTS)
        .map(|index| {
            let theta = index as f32 * TAU / CIRCUIT_KNOTS as f32;
            let bend = |unit: f32, west_half: f32| {
                if unit.abs() < 1.0e-6 {
                    0.0
                } else {
                    let half = if unit < 0.0 { west_half } else { CIRCUIT_HALF };
                    half * unit.signum() * unit.abs().powf(CIRCUIT_BULGE)
                }
            };
            Vec3::new(
                bend(theta.cos(), CIRCUIT_WEST_HALF),
                0.0,
                bend(theta.sin(), CIRCUIT_HALF),
            )
        })
        .collect();
    SampledSpline::from_spec(&SplineSpec::new(knots).closed())
        .expect("the patrol circuit has enough knots to compile")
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

pub fn float_hull(trigger: On<Add<Boat>>, mut commands: Commands) {
    let mut buoyant = Buoyant::with_probes(
        hull_probes()
            .into_iter()
            .zip(HULL_WEIGHTS)
            .map(|(offset, weight)| BuoyancyProbe::new(offset, HULL_DRAFT, weight))
            .collect(),
    );
    buoyant.lift_enabled = false;
    commands.entity(trigger.entity).insert((
        buoyant,
        BuoyancyWaterSamples::default(),
        HullRide::default(),
    ));
}

pub fn moor_the_fleet(
    fleet: Res<BoatFleet>,
    sea: Res<SeaState>,
    mut hulls: Query<(&mut Buoyant, &mut HullRide), With<Boat>>,
) {
    for (mut buoyant, mut ride) in &mut hulls {
        buoyant.enabled = fleet.enabled;
        ride.dry_level = sea.sea_level;
    }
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
        Transform::from_xyz(start.position.x, 0.0, start.position.z),
    ));
}

#[derive(Component)]
struct FittedShipModel;

fn fit_ship_models(
    mut commands: Commands,
    fleet: Query<&Children, With<Boat>>,
    mut models: Query<&mut Transform, Without<FittedShipModel>>,
) {
    for children in &fleet {
        for child in children.iter() {
            if let Ok(mut transform) = models.get_mut(child) {
                transform.scale *= Vec3::splat(MODEL_SCALE);
                commands.entity(child).insert(FittedShipModel);
            }
        }
    }
}

fn bake_hull_foam(
    mut commands: Commands,
    hulls: Query<(Entity, &GlobalTransform), (With<Boat>, Without<WaterFoamBody>)>,
    children: Query<&Children>,
    transforms: Query<&GlobalTransform>,
    meshed: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    meshes: Res<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut bake_queue: ResMut<SdfBakeQueue>,
) {
    for (hull, boat_global) in &hulls {
        let Some(geometry) = hull_waterline_geometry(
            hull,
            boat_global,
            &children,
            &transforms,
            &meshed,
            &meshes,
        ) else {
            continue;
        };
        let span = geometry.max - geometry.min;
        let resolution = hull_foam_resolution(span);
        let border = Vec3::splat(HULL_FOAM_MARGIN);
        let volume = SdfVolume::from_bounds(
            geometry.min - border,
            geometry.max + border,
            resolution.as_vec3(),
        );
        let image = images.add(uninit_sdf_image(resolution));
        bake_queue.push(GpuBakeSdfRequest {
            image: image.clone(),
            volume,
            vertices: geometry.vertices,
            indices: geometry.indices,
        });
        commands.entity(hull).insert(WaterFoamBody {
            volume,
            sdf: image,
            ready: true,
        });
    }
}

#[derive(Default)]
struct HullGeometry {
    vertices: Vec<Vec3>,
    indices: Vec<u32>,
    min: Vec3,
    max: Vec3,
}

fn triangle_touches_waterline(points: &[Vec3], triangle: &[u32]) -> bool {
    triangle.iter().any(|index| {
        let y = points[*index as usize].y;
        HULL_FOAM_BAND.x <= y && y <= HULL_FOAM_BAND.y
    })
}

impl HullGeometry {
    fn push_part(&mut self, mesh: &Mesh, to_hull: Mat4) {
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return;
        };
        let Some(triangles) = mesh.indices() else {
            return;
        };
        let points: Vec<Vec3> = positions
            .iter()
            .map(|p| to_hull.transform_point3(Vec3::from(*p)))
            .collect();
        let mut kept: Vec<u32> = Vec::new();
        for triangle in triangles.iter().map(|i| i as u32).collect::<Vec<u32>>().chunks(3) {
            if triangle.len() == 3 && triangle_touches_waterline(&points, triangle) {
                kept.extend_from_slice(triangle);
            }
        }
        if kept.is_empty() {
            return;
        }
        let base = self.vertices.len() as u32;
        self.vertices.extend_from_slice(&points);
        self.indices.extend(kept.iter().map(|index| index + base));
        for index in &kept {
            let point = points[*index as usize];
            self.min = self.min.min(point);
            self.max = self.max.max(point);
        }
    }
}

fn hull_waterline_geometry(
    hull: Entity,
    boat_global: &GlobalTransform,
    children: &Query<&Children>,
    transforms: &Query<&GlobalTransform>,
    meshed: &Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    meshes: &Assets<Mesh>,
) -> Option<HullGeometry> {
    let hull_from_world = boat_global.to_matrix().inverse();
    let mut geometry = HullGeometry {
        min: Vec3::splat(f32::MAX),
        max: Vec3::splat(f32::MIN),
        ..default()
    };
    let mut stack = vec![hull];
    while let Some(current) = stack.pop() {
        let Ok(kids) = children.get(current) else {
            continue;
        };
        for kid in kids.iter() {
            if let Ok((mesh3d, _)) = meshed.get(kid) {
                if let (Some(mesh), Ok(local)) = (meshes.get(mesh3d), transforms.get(kid)) {
                    geometry.push_part(mesh, hull_from_world * local.to_matrix());
                }
            }
            stack.push(kid);
        }
    }
    if geometry.indices.is_empty() {
        return None;
    }
    Some(geometry)
}

fn hull_foam_resolution(span: Vec3) -> UVec3 {
    let raw = Vec3::new(
        (span.x / HULL_FOAM_TEXEL).ceil(),
        (span.y / HULL_FOAM_TEXEL).ceil(),
        (span.z / HULL_FOAM_TEXEL).ceil(),
    )
    .max(Vec3::splat(2.0));
    let total = raw.x as usize * raw.y as usize * raw.z as usize;
    let shrink = if total <= MAX_HULL_FOAM_TEXELS {
        1.0
    } else {
        (MAX_HULL_FOAM_TEXELS as f32 / total as f32).powf(1.0 / 3.0)
    };
    UVec3::new(
        ((raw.x * shrink) as u32).max(2),
        ((raw.y * shrink) as u32).max(2),
        ((raw.z * shrink) as u32).max(2),
    )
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
        let (_, pitch, roll) = transform.rotation.to_euler(EulerRot::YXZ);
        transform.rotation = Quat::from_rotation_y(boat.heading)
            * Quat::from_rotation_x(pitch)
            * Quat::from_rotation_z(roll);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> PatrolRoute {
        PatrolRoute::circuit()
    }

    fn box_mesh(size: Vec3) -> Mesh {
        Cuboid::new(size.x, size.y, size.z).mesh().into()
    }

    fn empty_geometry() -> HullGeometry {
        HullGeometry {
            min: Vec3::splat(f32::MAX),
            max: Vec3::splat(f32::MIN),
            ..default()
        }
    }

    #[test]
    fn only_the_waterline_band_is_baked() {
        let mut geometry = empty_geometry();
        geometry.push_part(
            &box_mesh(Vec3::new(3.0, 1.0, 1.0)),
            Mat4::from_translation(Vec3::Y * 9.0),
        );
        assert!(
            geometry.indices.is_empty(),
            "rigging above the freeboard never enters the hull field"
        );

        geometry.push_part(
            &box_mesh(Vec3::new(3.0, 1.0, 1.0)),
            Mat4::from_translation(Vec3::Y * -0.4),
        );
        assert_eq!(geometry.indices.len(), 36);
        assert!((geometry.min.y + 0.9).abs() < 1e-5);
        assert!((geometry.max.y - 0.1).abs() < 1e-5);
    }

    #[test]
    fn the_hull_field_stays_within_the_texel_budget() {
        let huge = hull_foam_resolution(Vec3::splat(400.0));
        assert!(
            huge.x as usize * huge.y as usize * huge.z as usize <= MAX_HULL_FOAM_TEXELS,
            "{huge:?} exceeds the bake budget"
        );
        assert_eq!(hull_foam_resolution(Vec3::new(14.0, 4.4, 3.4)), UVec3::new(70, 22, 17));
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
        for step in 0..128 {
            let point = route.0.sample_at_distance(step as f32 * lap / 128.0).position;
            assert!(
                point.x.abs().max(point.z.abs()) > 140.0,
                "the circuit never cuts the island interior, got {point:?}"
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

    use bevy::time::TimeUpdateStrategy;

    use crate::buoyancy::{WaterPointSample, settle_hulls};

    const TICK: std::time::Duration = std::time::Duration::from_millis(20);
    const TIDE: f32 = -0.1;

    fn hull_afloat() -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(TICK))
            .insert_resource(SeaState {
                sea_level: TIDE,
                ..default()
            })
            .init_resource::<BoatFleet>()
            .add_observer(float_hull)
            .add_systems(FixedUpdate, (moor_the_fleet, settle_hulls).chain());
        let hull = app
            .world_mut()
            .spawn((Boat::default(), Transform::default()))
            .id();
        for _ in 0..2 {
            app.update();
        }
        (app, hull)
    }

    fn hand_the_hull(app: &mut App, hull: Entity, surfaces: [f32; 5]) {
        let mut samples = app
            .world_mut()
            .get_mut::<BuoyancyWaterSamples>(hull)
            .unwrap();
        samples.fit(hull_probes().len());
        for (sample, surface) in samples.samples.iter_mut().zip(surfaces) {
            *sample = WaterPointSample {
                surface_height: Some(surface),
                flow: Vec3::ZERO,
            };
        }
    }

    #[test]
    fn the_hull_carries_the_same_water_samples_as_a_swimmer() {
        let (app, hull) = hull_afloat();
        let buoyant = app.world().get::<Buoyant>(hull).unwrap();
        assert_eq!(buoyant.probes.len(), 5, "one reading per hull extreme");
        assert!(buoyant.enabled, "the ship is always in the water");
        assert!(
            !buoyant.lift_enabled,
            "the helm steers the ship, so the solver hands it no lift"
        );
    }

    #[test]
    fn a_moored_fleet_stops_reading_the_sea() {
        let (mut app, hull) = hull_afloat();
        app.world_mut().resource_mut::<BoatFleet>().enabled = false;
        for _ in 0..4 {
            app.update();
        }

        assert!(
            !app.world().get::<Buoyant>(hull).unwrap().enabled,
            "a moored hull stops sampling the water it is not riding"
        );
    }

    #[test]
    fn a_hull_the_flood_never_reads_keeps_the_sea_level() {
        let (app, hull) = hull_afloat();
        let transform = app.world().get::<Transform>(hull).unwrap();
        assert!(
            transform.is_finite(),
            "the hull is never thrown out of the world"
        );
        assert!(
            (transform.translation.y - TIDE).abs() < 1e-6,
            "dry ground still gives the ship a level to keep, got {}",
            transform.translation.y
        );
        assert!(
            !app.world()
                .get::<BuoyancyWaterSamples>(hull)
                .unwrap()
                .samples
                .iter()
                .any(|sample| sample.surface_height.is_some()),
            "spawning alone never samples the sea"
        );
    }

    #[test]
    fn a_hull_settles_on_the_surface_it_is_handed() {
        let (mut app, hull) = hull_afloat();
        hand_the_hull(&mut app, hull, [0.5; 5]);
        for _ in 0..600 {
            app.update();
        }

        let height = app.world().get::<Transform>(hull).unwrap().translation.y;
        assert!(
            (height - 0.5).abs() < 1e-2,
            "the hull settles on the water it was handed, got {height}"
        );
    }

    #[test]
    fn a_rising_sea_lifts_the_hull_without_jerking_it() {
        let (mut app, hull) = hull_afloat();
        hand_the_hull(&mut app, hull, [0.0; 5]);
        app.update();

        hand_the_hull(&mut app, hull, [1.0; 5]);
        app.update();
        let first = app.world().get::<Transform>(hull).unwrap().translation.y;
        assert!(
            first < 1.0,
            "the hull climbs toward the new sea level, not onto it, got {first}"
        );

        for _ in 0..600 {
            app.update();
        }
        let settled = app.world().get::<Transform>(hull).unwrap().translation.y;
        assert!(
            (settled - 1.0).abs() < 1e-2,
            "and settles on it, got {settled}"
        );
    }

    #[test]
    fn the_helm_turns_the_hull_without_flattening_its_lean() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(TICK))
            .insert_resource(SeaState {
                sea_level: TIDE,
                ..default()
            })
            .init_resource::<BoatFleet>()
            .insert_resource(PatrolRoute::circuit())
            .add_observer(float_hull)
            .add_systems(FixedUpdate, (moor_the_fleet, settle_hulls, sail_fleet).chain());
        let hull = app
            .world_mut()
            .spawn((
                Boat::default(),
                Visibility::default(),
                Transform::default(),
            ))
            .id();
        hand_the_hull(&mut app, hull, [0.0, 0.5, -0.5, 0.4, -0.4]);
        for _ in 0..600 {
            app.update();
        }

        let ride = app.world().get::<HullRide>(hull).unwrap();
        assert!(
            ride.pitch.abs() > 0.01 && ride.roll.abs() > 0.01,
            "the tilted sea leans the hull: {:?}",
            (ride.pitch, ride.roll)
        );
        let transform = app.world().get::<Transform>(hull).unwrap();
        let (yaw, pitch, roll) = transform.rotation.to_euler(EulerRot::YXZ);
        assert!(
            (pitch - ride.pitch).abs() < 1e-3 && (roll - ride.roll).abs() < 1e-3,
            "the helm keeps the lean the water gave the hull"
        );
        let heading = app.world().get::<Boat>(hull).unwrap().heading;
        assert!(
            (yaw - heading).abs() < 1e-3,
            "and still points where the helm steers"
        );
    }
}
