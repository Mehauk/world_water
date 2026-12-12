use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};
use bevy_shader_kit::{WaterDye, WaterMaterial, WorldField};
use bevy_splines::{
    CorridorProfile, CrossSection, ExtrudeConfig, SampledSpline, SplineSpec, extrude_corridor,
};

use crate::{
    OceanExclusionZone, SeaBed, SeaViewer, WaterBodies, WaterBody, WaterBodyId, WaterBodyKind,
    WaterSurface, boat::Boat, scalar_field_image, terrain_field_image,
};

pub const WORLD_HALF: f32 = 300.0;
pub const FIELD_CELLS: u32 = 256;
pub const TERRAIN_CELLS: u32 = 193;
pub const SEA_LEVEL: f32 = 0.0;
pub const RIVER_LEVEL: f32 = 3.0;
pub const RIVER_WIDTH: f32 = 9.0;

pub const LAKE_CROWN: (Vec2, Vec2) = (Vec2::new(-28.0, -28.0), Vec2::new(28.0, 28.0));
pub const LAKE_TERRACE: (Vec2, Vec2) = (Vec2::new(64.0, -16.0), Vec2::new(96.0, 16.0));
pub const LAKE_SHORE: (Vec2, Vec2) = (Vec2::new(-140.0, -20.0), Vec2::new(-108.0, 20.0));
pub const RIVER_BOUNDS: (Vec2, Vec2) = (Vec2::new(107.0, -140.0), Vec2::new(139.0, 140.0));

const LAKE_CROWN_LEVEL: f32 = 10.5;
const LAKE_TERRACE_LEVEL: f32 = 5.5;
const LAKE_SHORE_LEVEL: f32 = 0.5;

const STILL_DYE: WaterDye = WaterDye {
    shallow: Vec3::new(0.34, 0.62, 0.46),
    deep: Vec3::new(0.04, 0.20, 0.14),
    beers_law: 1.1,
    depth_offset: 0.0,
    tint_exponent: 1.0,
    pad0: 0.0,
};

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub half: f32,
    pub height: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Pit {
    pub min: Vec2,
    pub max: Vec2,
    pub floor: f32,
}

impl Pit {
    fn holds(&self, at: Vec2) -> bool {
        at.x >= self.min.x && at.x <= self.max.x && at.y >= self.min.y && at.y <= self.max.y
    }
}

#[derive(Clone, Debug, Resource)]
pub struct Staircase {
    pub steps: Vec<Step>,
    pub pits: Vec<Pit>,
}

impl Staircase {
    pub fn terrace() -> Self {
        Self {
            steps: vec![
                Step {
                    half: 300.0,
                    height: -9.0,
                },
                Step {
                    half: 240.0,
                    height: -3.0,
                },
                Step {
                    half: 145.0,
                    height: 2.0,
                },
                Step {
                    half: 100.0,
                    height: 7.0,
                },
                Step {
                    half: 45.0,
                    height: 12.0,
                },
            ],
            pits: vec![
                Pit {
                    min: LAKE_CROWN.0,
                    max: LAKE_CROWN.1,
                    floor: 8.0,
                },
                Pit {
                    min: LAKE_TERRACE.0,
                    max: LAKE_TERRACE.1,
                    floor: 3.0,
                },
                Pit {
                    min: LAKE_SHORE.0,
                    max: LAKE_SHORE.1,
                    floor: -2.0,
                },
            ],
        }
    }
}

impl SeaBed for Staircase {
    fn ground_height(&self, x: f32, z: f32) -> f32 {
        let at = Vec2::new(x, z);
        let mut height = self.steps.first().map(|step| step.height).unwrap_or(0.0);
        for step in &self.steps {
            if x.abs() <= step.half && z.abs() <= step.half {
                height = step.height;
            }
        }
        self.pits
            .iter()
            .filter(|pit| pit.holds(at))
            .map(|pit| pit.floor)
            .fold(height, f32::min)
    }

    fn spill_height(&self, x: f32, z: f32) -> f32 {
        self.ground_height(x, z)
    }

    fn texel(&self) -> Vec2 {
        Vec2::splat(2.0 * WORLD_HALF / FIELD_CELLS as f32)
    }
}

#[derive(Resource)]
pub struct RiverRoute(pub SampledSpline);

pub fn river_knots() -> Vec<Vec3> {
    [
        (122.0, -140.0),
        (130.0, -70.0),
        (116.0, 0.0),
        (130.0, 70.0),
        (122.0, 140.0),
    ]
    .into_iter()
    .map(|(x, z)| Vec3::new(x, RIVER_LEVEL, z))
    .collect()
}

pub fn demo_bodies() -> WaterBodies {
    let mut bodies = WaterBodies::default();

    let mut ocean = WaterBody::new(WaterBodyId::OCEAN, WaterBodyKind::Ocean, "Ocean");
    ocean.base_level = SEA_LEVEL;
    ocean.bounds = (Vec2::splat(-WORLD_HALF), Vec2::splat(WORLD_HALF));
    ocean.exclusion_zones = vec![
        OceanExclusionZone::rect(LAKE_CROWN.0, LAKE_CROWN.1),
        OceanExclusionZone::rect(LAKE_TERRACE.0, LAKE_TERRACE.1),
        OceanExclusionZone::rect(LAKE_SHORE.0, LAKE_SHORE.1),
        OceanExclusionZone::rect(RIVER_BOUNDS.0, RIVER_BOUNDS.1),
    ];
    bodies.insert(ocean);

    for (id, name, bounds, level) in [
        (WaterBodyId(1), "Lake Crown", LAKE_CROWN, LAKE_CROWN_LEVEL),
        (WaterBodyId(2), "Lake Terrace", LAKE_TERRACE, LAKE_TERRACE_LEVEL),
        (WaterBodyId(3), "Lake Shore", LAKE_SHORE, LAKE_SHORE_LEVEL),
    ] {
        let mut lake = WaterBody::new(id, WaterBodyKind::LakeBasin, name);
        lake.base_level = level;
        lake.bounds = bounds;
        lake.material.dye = STILL_DYE;
        bodies.insert(lake);
    }

    let mut river = WaterBody::new(WaterBodyId(4), WaterBodyKind::RiverSpline, "Terrace River");
    river.base_level = RIVER_LEVEL;
    river.bounds = RIVER_BOUNDS;
    river.material.dye = WaterDye {
        shallow: Vec3::new(0.42, 0.72, 0.66),
        deep: Vec3::new(0.05, 0.24, 0.30),
        ..STILL_DYE
    };
    bodies.insert(river);

    bodies
}

#[derive(Resource)]
pub struct DemoField {
    pub resolution: UVec2,
    pub bounds_min: Vec2,
    pub size: Vec2,
    pub heights: Vec<f32>,
    pub spill: Vec<f32>,
    pub depths: Vec<f32>,
}

impl DemoField {
    pub fn bake(bed: &Staircase, bodies: &WaterBodies) -> Self {
        let resolution = UVec2::splat(FIELD_CELLS);
        let size = Vec2::splat(2.0 * WORLD_HALF);
        let bounds_min = Vec2::splat(-WORLD_HALF);
        let texel = size / resolution.as_vec2();
        let count = resolution.x as usize * resolution.y as usize;
        let mut heights = Vec::with_capacity(count);
        let mut spill = Vec::with_capacity(count);
        let mut depths = Vec::with_capacity(count);
        for j in 0..resolution.y {
            for i in 0..resolution.x {
                let at = bounds_min + (Vec2::new(i as f32, j as f32) + Vec2::splat(0.5)) * texel;
                let ground = bed.ground_height(at.x, at.y);
                let mut depth: f32 = 0.0;
                for body in bodies.iter() {
                    if body.covers(at) && !body.is_excluded(at) {
                        depth = depth.max((body.base_level - ground).max(0.0));
                    }
                }
                heights.push(ground);
                spill.push(bed.spill_height(at.x, at.y));
                depths.push(depth);
            }
        }
        Self {
            resolution,
            bounds_min,
            size,
            heights,
            spill,
            depths,
        }
    }

    pub fn world_field(&self) -> WorldField {
        WorldField {
            bounds_min: self.bounds_min,
            inv_size: Vec2::splat(1.0) / self.size,
        }
    }

    pub fn surface_at(&self, x: f32, z: f32) -> Option<f32> {
        let cell = (Vec2::new(x, z) - self.bounds_min) * self.resolution.as_vec2() / self.size;
        let column = cell.x.floor() as i32;
        let row = cell.y.floor() as i32;
        if column < 0 || row < 0 || column >= self.resolution.x as i32 || row >= self.resolution.y as i32 {
            return None;
        }
        let index = row as usize * self.resolution.x as usize + column as usize;
        let depth = self.depths.get(index).copied().unwrap_or(0.0);
        if depth > 0.0 {
            Some(self.heights[index] + depth)
        } else {
            None
        }
    }
}

#[derive(Component)]
pub struct DemoCamera;

#[derive(Component)]
pub struct BodySurface {
    pub id: WaterBodyId,
    pub level: f32,
}

pub struct DemoPlugin;

impl Plugin for DemoPlugin {
    fn build(&self, app: &mut App) {
        let staircase = Staircase::terrace();
        let bodies = demo_bodies();
        let field = DemoField::bake(&staircase, &bodies);
        let route = SampledSpline::from_spec(&SplineSpec::new(river_knots()))
            .expect("the river spline has enough knots to compile");
        app.insert_resource(staircase)
            .insert_resource(bodies)
            .insert_resource(field)
            .insert_resource(RiverRoute(route))
            .add_systems(Startup, (spawn_terrain, spawn_body_surfaces))
            .add_systems(
                Update,
                (
                    upload_fields,
                    sync_body_surfaces,
                    ride_the_sea,
                    drive_viewer,
                    steer_camera,
                )
                    .chain(),
            );
    }
}

fn spawn_terrain(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    staircase: Res<Staircase>,
    field: Res<DemoField>,
) {
    commands.spawn((
        Name::new("Staircase"),
        Mesh3d(meshes.add(heightfield_mesh(
            &staircase,
            TERRAIN_CELLS,
            field.bounds_min,
            field.size,
        ))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.44, 0.46, 0.38),
            perceptual_roughness: 0.92,
            ..default()
        })),
    ));
}

fn spawn_body_surfaces(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut water: ResMut<Assets<WaterMaterial>>,
    bodies: Res<WaterBodies>,
    route: Res<RiverRoute>,
) {
    for body in bodies.iter() {
        let mesh = match body.kind {
            WaterBodyKind::Ocean => continue,
            WaterBodyKind::RiverSpline => extrude_corridor(
                &route.0,
                &CorridorProfile::uniform(RIVER_WIDTH, 0.0, 1.0),
                &CrossSection::ribbon(4),
                &ExtrudeConfig::default(),
                None,
            ),
            WaterBodyKind::LakeBasin | WaterBodyKind::CustomMesh => {
                flat_quad(body.bounds, body.base_level)
            }
        };
        commands.spawn((
            Name::new(format!("{} Surface", body.name)),
            BodySurface {
                id: body.id,
                level: body.base_level,
            },
            Mesh3d(meshes.add(mesh)),
            MeshMaterial3d(water.add(WaterMaterial::default())),
        ));
    }
}

fn upload_fields(
    field: Res<DemoField>,
    surface: Option<Res<WaterSurface>>,
    mut water: ResMut<Assets<WaterMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut uploaded: Local<bool>,
) {
    if *uploaded {
        return;
    }
    let Some(surface) = surface else {
        return;
    };
    let Some(mut material) = water.get_mut(&surface.material) else {
        return;
    };
    let world = field.world_field();
    material.extension.terrain_field = world;
    material.extension.terrain_height =
        images.add(terrain_field_image(field.resolution, &field.heights, &field.spill));
    material.extension.flood_field = world;
    material.extension.flood_depth = images.add(scalar_field_image(field.resolution, &field.depths));
    *uploaded = true;
}

fn sync_body_surfaces(
    surface: Option<Res<WaterSurface>>,
    bodies: Res<WaterBodies>,
    mut water: ResMut<Assets<WaterMaterial>>,
    hulls: Query<(&BodySurface, &MeshMaterial3d<WaterMaterial>)>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some(template) = water.get(&surface.material).cloned() else {
        return;
    };
    for (body, handle) in &hulls {
        let Some(mut material) = water.get_mut(&handle.0) else {
            continue;
        };
        *material = template.clone();
        material.extension.params.water_height = body.level;
        if let Some(data) = bodies.get(body.id) {
            material.extension.dye_settings = data.material.dye;
        }
    }
}

fn ride_the_sea(field: Res<DemoField>, mut hulls: Query<&mut Transform, With<Boat>>) {
    for mut transform in &mut hulls {
        if let Some(surface) = field.surface_at(transform.translation.x, transform.translation.z) {
            transform.translation.y = surface;
        }
    }
}

fn drive_viewer(
    cameras: Query<&GlobalTransform, With<DemoCamera>>,
    mut viewer: ResMut<SeaViewer>,
) {
    let Some(camera) = cameras.iter().next() else {
        return;
    };
    viewer.position = camera.translation();
}

fn steer_camera(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut cameras: Query<&mut Transform, With<DemoCamera>>,
) {
    let Some(mut transform) = cameras.iter_mut().next() else {
        return;
    };
    let dt = time.delta_secs();
    let held = |codes: [KeyCode; 2]| codes.iter().any(|code| keys.pressed(*code));

    if held([KeyCode::ArrowLeft, KeyCode::KeyA]) {
        transform.rotate_y(1.6 * dt);
    }
    if held([KeyCode::ArrowRight, KeyCode::KeyD]) {
        transform.rotate_y(-1.6 * dt);
    }
    if held([KeyCode::ArrowUp, KeyCode::KeyW]) {
        transform.rotate_local_x(1.2 * dt);
    }
    if held([KeyCode::ArrowDown, KeyCode::KeyS]) {
        transform.rotate_local_x(-1.2 * dt);
    }

    let mut drift = Vec3::ZERO;
    if keys.pressed(KeyCode::KeyE) {
        drift += *transform.forward();
    }
    if keys.pressed(KeyCode::KeyQ) {
        drift -= *transform.forward();
    }
    if keys.pressed(KeyCode::Space) {
        drift += Vec3::Y;
    }
    if keys.pressed(KeyCode::ShiftLeft) {
        drift -= Vec3::Y;
    }
    transform.translation += drift.normalize_or_zero() * 90.0 * dt;
}

fn heightfield_mesh(bed: &Staircase, cells: u32, bounds_min: Vec2, size: Vec2) -> Mesh {
    let side = cells.max(2) as usize;
    let step = size / (side - 1) as f32;
    let mut positions = Vec::with_capacity(side * side);
    let mut normals = Vec::with_capacity(side * side);
    let mut uvs = Vec::with_capacity(side * side);
    let mut indices = Vec::with_capacity((side - 1) * (side - 1) * 6);
    for j in 0..side {
        for i in 0..side {
            let at = bounds_min + Vec2::new(i as f32, j as f32) * step;
            let height = bed.ground_height(at.x, at.y);
            let slope_x = bed.ground_height(at.x + step.x, at.y) - bed.ground_height(at.x - step.x, at.y);
            let slope_z = bed.ground_height(at.x, at.y + step.y) - bed.ground_height(at.x, at.y - step.y);
            positions.push([at.x, height, at.y]);
            normals.push(
                Vec3::new(-slope_x, 2.0 * step.x, -slope_z)
                    .normalize_or_zero()
                    .to_array(),
            );
            uvs.push([
                i as f32 / (side - 1) as f32,
                j as f32 / (side - 1) as f32,
            ]);
        }
    }
    let vertex = |i: usize, j: usize| -> u32 { (j * side + i) as u32 };
    for j in 0..side - 1 {
        for i in 0..side - 1 {
            indices.extend_from_slice(&[
                vertex(i, j),
                vertex(i, j + 1),
                vertex(i + 1, j + 1),
                vertex(i, j),
                vertex(i + 1, j + 1),
                vertex(i + 1, j),
            ]);
        }
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn flat_quad(bounds: (Vec2, Vec2), level: f32) -> Mesh {
    let (min, max) = bounds;
    let positions = vec![
        [min.x, level, min.y],
        [max.x, level, min.y],
        [max.x, level, max.y],
        [min.x, level, max.y],
    ];
    let normals = vec![[0.0, 1.0, 0.0]; 4];
    let uvs = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_indices(Indices::U32(vec![0, 2, 1, 0, 3, 2]));
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world() -> (Staircase, WaterBodies, DemoField) {
        let staircase = Staircase::terrace();
        let bodies = demo_bodies();
        let field = DemoField::bake(&staircase, &bodies);
        (staircase, bodies, field)
    }

    #[test]
    fn the_terrace_steps_down_towards_the_sea() {
        let staircase = Staircase::terrace();
        let ground: Vec<f32> = [0.0, 80.0, 120.0, 200.0, 290.0]
            .iter()
            .map(|out| staircase.ground_height(*out, 40.0))
            .collect();
        assert_eq!(ground, vec![12.0, 7.0, 2.0, -3.0, -9.0]);
    }

    #[test]
    fn the_pits_cut_the_lake_beds_out_of_the_steps() {
        let staircase = Staircase::terrace();
        assert_eq!(staircase.ground_height(0.0, 0.0), 8.0);
        assert_eq!(staircase.ground_height(80.0, 0.0), 3.0);
        assert_eq!(staircase.ground_height(-120.0, 0.0), -2.0);
    }

    #[test]
    fn every_lake_floats_above_its_bed() {
        let (_, bodies, field) = world();
        for (centre, level) in [
            (Vec2::ZERO, LAKE_CROWN_LEVEL),
            (Vec2::new(80.0, 0.0), LAKE_TERRACE_LEVEL),
            (Vec2::new(-120.0, 0.0), LAKE_SHORE_LEVEL),
        ] {
            let body = bodies.body_at(centre).expect("a body covers the lake");
            assert_eq!(body.kind, WaterBodyKind::LakeBasin, "{centre}");
            assert_eq!(body.base_level, level);
            let surface = field.surface_at(centre.x, centre.y).expect("the lake is wet");
            assert!((surface - level).abs() < 1.0e-4, "{centre} floats on its level");
        }
    }

    #[test]
    fn the_river_ribbon_holds_water_across_the_terrace() {
        let (_, bodies, field) = world();
        let on_course = Vec2::new(122.0, 0.0);
        assert_eq!(bodies.body_at(on_course).map(|b| b.kind), Some(WaterBodyKind::RiverSpline));
        let surface = field.surface_at(on_course.x, on_course.y).expect("the river floats");
        assert!((surface - RIVER_LEVEL).abs() < 1.0e-4);
    }

    #[test]
    fn the_ocean_gives_way_where_the_other_bodies_are() {
        let (_, bodies, _) = world();
        for at in [
            Vec2::ZERO,
            Vec2::new(80.0, 0.0),
            Vec2::new(-124.0, 0.0),
            Vec2::new(122.0, 0.0),
        ] {
            assert_ne!(
                bodies.body_at(at).map(|body| body.id),
                Some(WaterBodyId::OCEAN),
                "{at} belongs to a body of its own"
            );
        }
        assert_eq!(
            bodies.body_at(Vec2::new(200.0, 0.0)).map(|body| body.id),
            Some(WaterBodyId::OCEAN)
        );
    }

    #[test]
    fn dry_ground_never_reports_a_surface() {
        let (_, _, field) = world();
        assert!(field.surface_at(0.0, 40.0).is_none(), "the pit rim stays dry");
        assert!(
            field.surface_at(100.0, 60.0).is_none(),
            "the step between lakes stays dry"
        );
        assert!(field.surface_at(290.0, 290.0).is_some(), "the outer ring is sea");
    }

    #[test]
    fn the_ship_circuit_stays_afloat() {
        let (_, _, field) = world();
        for angle in 0..16 {
            let theta = angle as f32 * std::f32::consts::TAU / 16.0;
            let bend = |unit: f32| 180.0 * unit.signum() * unit.abs().powf(0.4);
            let at = Vec2::new(bend(theta.cos()), bend(theta.sin()));
            assert!(
                field.surface_at(at.x, at.y).is_some(),
                "the patrol circuit at {at} never runs aground"
            );
        }
    }

    #[test]
    fn the_field_spans_the_whole_terrace() {
        let (staircase, _, field) = world();
        assert_eq!(field.heights.len(), (FIELD_CELLS * FIELD_CELLS) as usize);
        assert_eq!(field.depths.len(), field.heights.len());
        assert_eq!(field.world_field().bounds_min, Vec2::splat(-WORLD_HALF));
        assert!(
            field
                .heights
                .iter()
                .zip(field.spill.iter())
                .all(|(height, spill)| (height - spill).abs() < 1.0e-6),
            "the terrace drains straight into the sea it sits above"
        );
        assert_eq!(staircase.texel() * field.resolution.as_vec2(), field.size);
    }
}
