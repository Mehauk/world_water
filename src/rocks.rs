use bevy::{mesh::VertexAttributeValues, prelude::*};
use bevy_shader_kit::{GpuBakeSdfRequest, SdfBakeQueue, uninit_sdf_image};

use crate::render::surface_wave::WaveObstacle;
use crate::simulation::foam::{ObstacleField, ObstacleVolume};
use crate::simulation::obstacles::{ObstacleBody, build_obstacle_atlas};

#[derive(Component)]
pub struct Rock {
    pub height: f32,
    pub base: f32,
    pub water: f32,
}

#[derive(Component)]
struct RockFitted;

pub struct RocksPlugin;

impl Plugin for RocksPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (fit_rock_models, bake_rock_obstacles).chain());
    }
}

fn position_bounds(positions: &[[f32; 3]]) -> Option<(Vec3, Vec3)> {
    let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for point in positions {
        let at = Vec3::new(point[0], point[1], point[2]);
        min = min.min(at);
        max = max.max(at);
    }
    (min.x <= max.x).then_some((min, max))
}

fn scene_bounds(
    root: &[Entity],
    children: &Query<&Children>,
    transforms: &Query<&Transform, Without<Rock>>,
    models: &Query<&Mesh3d>,
    meshes: &Assets<Mesh>,
) -> Option<(Vec3, Vec3)> {
    let mut stack: Vec<(Entity, Mat4)> =
        root.iter().map(|entity| (*entity, Mat4::IDENTITY)).collect();
    let mut min = Vec3::splat(f32::MAX);
    let mut max = Vec3::splat(f32::MIN);
    let mut found = false;
    while let Some((entity, parent)) = stack.pop() {
        let Ok(transform) = transforms.get(entity) else {
            continue;
        };
        let to_root = parent * transform.to_matrix();
        if let Ok(mesh3d) = models.get(entity) {
            if let Some(bounds) = meshes
                .get(&mesh3d.0)
                .and_then(|mesh| mesh.attribute(Mesh::ATTRIBUTE_POSITION))
                .and_then(|positions| match positions {
                    VertexAttributeValues::Float32x3(values) => Some(position_bounds(values)),
                    _ => None,
                })
                .flatten()
            {
                for index in 0..8 {
                    let pick = vec3(
                        f32::from(index & 1 == 1),
                        f32::from(index & 2 == 2),
                        f32::from(index & 4 == 4),
                    );
                    let corner = bounds.0 * (Vec3::ONE - pick) + bounds.1 * pick;
                    let at = to_root.transform_point3(corner);
                    min = min.min(at);
                    max = max.max(at);
                    found = true;
                }
            }
        }
        if let Ok(kids) = children.get(entity) {
            stack.extend(kids.iter().map(|kid| (kid, to_root)));
        }
    }
    found.then_some((min, max))
}

fn fit_rock_models(
    mut commands: Commands,
    rocks: Query<(Entity, &Rock, &Children), Without<RockFitted>>,
    children: Query<&Children>,
    transforms: Query<&Transform, Without<Rock>>,
    models: Query<&Mesh3d>,
    meshes: Res<Assets<Mesh>>,
    mut roots: Query<&mut Transform, With<Rock>>,
) {
    for (entity, rock, kids) in &rocks {
        let Some((min, max)) = scene_bounds(kids, &children, &transforms, &models, &meshes) else {
            continue;
        };
        let natural = max.y - min.y;
        if natural <= 0.0 {
            continue;
        }
        let scale = rock.height / natural;
        let radius = [
            vec2(min.x, min.z),
            vec2(min.x, max.z),
            vec2(max.x, min.z),
            vec2(max.x, max.z),
        ]
        .into_iter()
        .map(|corner| corner.length())
        .fold(0.0f32, f32::max)
            * scale;
        let Ok(mut transform) = roots.get_mut(entity) else {
            continue;
        };
        transform.scale = Vec3::splat(scale);
        transform.translation = vec3(
            transform.translation.x - (min.x + max.x) * 0.5 * scale,
            rock.base - min.y * scale,
            transform.translation.z - (min.z + max.z) * 0.5 * scale,
        );
        commands.entity(entity).insert((
            RockFitted,
            WaveObstacle { radius },
            Visibility::Visible,
        ));
    }
}

fn scene_triangles(
    root: Entity,
    to_world: Mat4,
    children: &Query<&Children>,
    transforms: &Query<&Transform, Without<Rock>>,
    models: &Query<&Mesh3d>,
    meshes: &Assets<Mesh>,
    vertices: &mut Vec<Vec3>,
    indices: &mut Vec<u32>,
) {
    let mut stack: Vec<(Entity, Mat4)> = children
        .get(root)
        .map(|kids| kids.iter().map(|kid| (kid, to_world)).collect())
        .unwrap_or_default();
    while let Some((entity, parent)) = stack.pop() {
        let Ok(transform) = transforms.get(entity) else {
            continue;
        };
        let to_world = parent * transform.to_matrix();
        if let Ok(mesh3d) = models.get(entity) {
            if let Some(mesh) = meshes.get(&mesh3d.0) {
                let points = mesh
                    .attribute(Mesh::ATTRIBUTE_POSITION)
                    .and_then(|positions| match positions {
                        VertexAttributeValues::Float32x3(values) => Some(values),
                        _ => None,
                    });
                if let (Some(points), Some(triangles)) = (points, mesh.indices()) {
                    if !triangles.is_empty() {
                        let base = vertices.len() as u32;
                        vertices.extend(
                            points
                                .iter()
                                .map(|p| to_world.transform_point3(Vec3::new(p[0], p[1], p[2]))),
                        );
                        indices.extend(triangles.iter().map(|index| base + index as u32));
                    }
                }
            }
        }
        if let Ok(kids) = children.get(entity) {
            stack.extend(kids.iter().map(|kid| (kid, to_world)));
        }
    }
}

fn bake_rock_obstacles(
    mut commands: Commands,
    rocks: Query<(Entity, &Rock, &Transform, Option<&RockFitted>)>,
    children: Query<&Children>,
    transforms: Query<&Transform, Without<Rock>>,
    models: Query<&Mesh3d>,
    meshes: Res<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut bake_queue: ResMut<SdfBakeQueue>,
    mut baked: Local<bool>,
) {
    let total = rocks.iter().count();
    let unfitted = rocks.iter().filter(|(_, _, _, fitted)| fitted.is_none()).count();
    if *baked || total == 0 || unfitted > 0 {
        return;
    }
    let mut bodies: Vec<ObstacleBody> = Vec::new();
    let mut centres: Vec<Vec3> = Vec::new();
    for (entity, rock, transform, _) in rocks.iter() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        scene_triangles(
            entity,
            transform.to_matrix(),
            &children,
            &transforms,
            &models,
            &meshes,
            &mut vertices,
            &mut indices,
        );
        if vertices.is_empty() {
            return;
        }
        let centre = vertices
            .iter()
            .fold(Vec3::ZERO, |acc, v| acc + *v)
            / vertices.len() as f32;
        centres.push(centre);
        bodies.push(ObstacleBody {
            water: rock.water,
            vertices,
            indices,
        });
    }
    let atlas = build_obstacle_atlas(&bodies);
    let triangles = atlas.indices.len() / 3;
    let image = images.add(uninit_sdf_image(atlas.resolution));
    bake_queue.push(GpuBakeSdfRequest {
        image: image.clone(),
        volume: atlas.bake_volume,
        vertices: atlas.vertices,
        indices: atlas.indices,
    });
    commands.insert_resource(ObstacleField {
        sdf: image,
        volumes: atlas
            .volumes
            .iter()
            .copied()
            .zip(centres)
            .map(|(volume, centre)| ObstacleVolume { volume, centre })
            .collect(),
    });
    info!(
        "obstacle sdf atlas {}x{}x{} over {} rocks, {} triangles",
        atlas.resolution.x,
        atlas.resolution.y,
        atlas.resolution.z,
        bodies.len(),
        triangles
    );
    *baked = true;
}
