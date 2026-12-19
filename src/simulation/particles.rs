use bevy::asset::RenderAssetUsages;
use bevy::mesh::PrimitiveTopology;
use bevy::pbr::{MeshMaterial3d, StandardMaterial};
use bevy::prelude::*;
use bevy::render::mesh::Indices;

use crate::bodies::bake::BakedWaterField;
use crate::ocean::coast_bake::{
    CLIFF_SPRAY_MIN_CLIFF, CLIFF_SPRAY_MIN_IMPACT, CLIFF_SPRAY_REACH, CoastalField,
};
use crate::simulation::obstacle::RockSplashes;
use crate::ocean::quality::WaterQualityConfig;

pub const SPRAY_MAX: usize = 512;

const SPRAY_GRAVITY: f32 = -9.0;
const MIST_DRIFT: f32 = 1.1;
const SPRAY_LIFE: f32 = 1.1;
const MIST_LIFE: f32 = 2.6;
const EMIT_PER_SECOND: f32 = 120.0;
const EMITTER_STRENGTH_FLOOR: f32 = 0.25;
const EMITTER_MAX: usize = 32;
const CLIFF_EMITTER_MAX: usize = 12;
const CLIFF_EMITTER_STRIDE: usize = 4;
const SPRAY_SPEED: f32 = 4.5;
const MIST_SPEED: f32 = 0.7;
const MIST_ALPHA: f32 = 0.25;
const SPRAY_ALPHA: f32 = 0.6;

#[derive(Clone, Copy, Debug)]
pub struct SprayParticle {
    pub position: Vec3,
    pub velocity: Vec3,
    pub age: f32,
    pub life: f32,
    pub size: f32,
    pub mist: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SprayEmitter {
    pub position: Vec3,
    pub strength: f32,
}

#[derive(Resource, Default)]
pub struct SprayEmitters {
    pub points: Vec<SprayEmitter>,
}

#[derive(Resource, Default)]
pub struct SpraySim {
    pub particles: Vec<SprayParticle>,
    carry: f32,
    rng: u32,
}

impl SpraySim {
    fn next_unit(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.rng >> 8) as f32 / (1u32 << 24) as f32
    }
}

#[derive(Component)]
struct SprayMeshEntity;

pub struct SprayPlugin;

impl Plugin for SprayPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SprayEmitters>()
            .init_resource::<SpraySim>()
            .add_systems(Startup, init_spray_entity)
            .add_systems(
                Update,
                (derive_spray_emitters, advance_spray, build_spray_mesh).chain(),
            );
    }
}

fn spray_material() -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgba(1.0, 1.0, 1.0, 1.0),
        emissive: LinearRgba::new(0.85, 0.92, 1.0, 1.0),
        alpha_mode: AlphaMode::Add,
        cull_mode: None,
        ..default()
    }
}

fn empty_mesh() -> Mesh {
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn init_spray_entity(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((
        Name::new("Waterfall Spray"),
        SprayMeshEntity,
        Mesh3d(meshes.add(empty_mesh())),
        MeshMaterial3d(materials.add(spray_material())),
        Visibility::Hidden,
    ));
}

fn derive_spray_emitters(
    baked: Option<Res<BakedWaterField>>,
    coastal: Option<Res<CoastalField>>,
    splashes: Option<Res<RockSplashes>>,
    mut emitters: ResMut<SprayEmitters>,
) {
    if baked.is_none() && coastal.is_none() && splashes.is_none() {
        return;
    }
    let baked_changed = baked.as_ref().is_some_and(|field| field.is_changed());
    let coastal_changed = coastal.as_ref().is_some_and(|field| field.is_changed());
    let splashing = splashes.as_ref().is_some_and(|s| !s.points.is_empty());
    if !baked_changed && !coastal_changed && !splashing {
        return;
    }
    let mut points: Vec<SprayEmitter> = Vec::new();
    if let Some(field) = baked.as_deref() {
        for y in 0..field.spec.resolution {
            for x in 0..field.spec.resolution {
                let i = field.index(x, y);
                if field.plunge[i] > EMITTER_STRENGTH_FLOOR {
                    points.push(SprayEmitter {
                        position: field.spec.cell_center(x, y).extend(field.height[i]),
                        strength: field.plunge[i],
                    });
                }
            }
        }
    }
    if let Some(field) = coastal.as_deref() {
        points.extend(cliff_spray_points(field));
    }
    if let Some(splashes) = splashes.as_deref() {
        points.extend(splashes.points.iter().map(|(at, _)| SprayEmitter {
            position: *at,
            strength: 0.8,
        }));
    }
    points.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    points.truncate(EMITTER_MAX);
    emitters.points = points;
}

fn cliff_spray_points(coastal: &CoastalField) -> Vec<SprayEmitter> {
    let grid = &coastal.0;
    let side = grid.spec.resolution.x.min(grid.spec.resolution.y) as usize;
    let stride = CLIFF_EMITTER_STRIDE.max(side / 64);
    let swell = grid.swell_dir.try_normalize().unwrap_or(Vec2::Y);
    let mut points = Vec::new();
    for row in (0..side).step_by(stride) {
        for column in (0..side).step_by(stride) {
            let i = row * side + column;
            if grid.cliff[i] < CLIFF_SPRAY_MIN_CLIFF {
                continue;
            }
            if grid.sdf[i] <= 0.0 || grid.sdf[i] > CLIFF_SPRAY_REACH {
                continue;
            }
            let impact = grid.exposure[i]
                * grid.cliff[i]
                * swell.dot(-grid.normal[i]).clamp(0.1, 1.0);
            if impact < CLIFF_SPRAY_MIN_IMPACT {
                continue;
            }
            let at = grid.spec.bounds_min
                + (Vec2::new(column as f32, row as f32) + Vec2::splat(0.5)) * grid.spec.cell;
            points.push(SprayEmitter {
                position: at.extend(grid.sea_level),
                strength: impact,
            });
        }
    }
    points.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    points.truncate(CLIFF_EMITTER_MAX);
    points
}

fn advance_spray(
    time: Res<Time>,
    quality: Res<WaterQualityConfig>,
    emitters: Res<SprayEmitters>,
    mut sim: ResMut<SpraySim>,
) {
    let dt = time.delta_secs().min(0.1);
    if !quality.waterfall_particles || emitters.points.is_empty() {
        sim.particles.clear();
        return;
    }
    let total_strength: f32 = emitters.points.iter().map(|e| e.strength).sum();
    sim.carry += EMIT_PER_SECOND * dt * total_strength / emitters.points.len() as f32;
    while sim.carry >= 1.0 && sim.particles.len() < SPRAY_MAX {
        sim.carry -= 1.0;
        let emitter = &emitters.points[(sim.rng as usize) % emitters.points.len()];
        let mist = sim.next_unit() < 0.4;
        let angle = sim.next_unit() * std::f32::consts::TAU;
        let speed = if mist { MIST_SPEED } else { SPRAY_SPEED * (0.4 + sim.next_unit() * 0.6) };
        let up = if mist { MIST_DRIFT } else { 2.0 + sim.next_unit() * 3.0 };
        let size = if mist { 1.6 + sim.next_unit() } else { 0.35 + sim.next_unit() * 0.4 };
        let position = emitter.position
            + vec3(
                angle.cos() * emitter.strength * 1.5,
                0.0,
                angle.sin() * emitter.strength * 1.5,
            );
        sim.particles.push(SprayParticle {
            position,
            velocity: vec3(angle.cos() * speed, up, angle.sin() * speed),
            age: 0.0,
            life: if mist { MIST_LIFE } else { SPRAY_LIFE },
            size,
            mist,
        });
    }
    for particle in &mut sim.particles {
        particle.age += dt;
        if particle.mist {
            particle.velocity.y += MIST_DRIFT * dt * 0.5;
            particle.velocity *= 1.0 - dt * 0.6;
        } else {
            particle.velocity.y += SPRAY_GRAVITY * dt;
        }
        particle.position += particle.velocity * dt;
    }
    sim.particles.retain(|p| p.age < p.life);
}

fn build_spray_mesh(
    sim: Res<SpraySim>,
    mut meshes: ResMut<Assets<Mesh>>,
    cameras: Query<&GlobalTransform, With<Camera>>,
    entity: Single<(Entity, &Mesh3d), With<SprayMeshEntity>>,
    mut commands: Commands,
) {
    let (entity, handle) = *entity;
    let Ok(camera) = cameras.single() else {
        return;
    };
    let Some(mut mesh) = meshes.get_mut(handle.id()) else {
        return;
    };
    if sim.particles.is_empty() {
        *mesh = empty_mesh();
        commands.entity(entity).insert(Visibility::Hidden);
        return;
    }
    let rotation = camera.compute_transform().rotation;
    let right = rotation * Vec3::X;
    let up = rotation * Vec3::Y;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(sim.particles.len() * 4);
    let mut colors: Vec<[f32; 4]> = Vec::with_capacity(sim.particles.len() * 4);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(sim.particles.len() * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(sim.particles.len() * 6);
    for (i, p) in sim.particles.iter().enumerate() {
        let t = p.age / p.life;
        let alpha = (1.0 - t) * if p.mist { MIST_ALPHA } else { SPRAY_ALPHA };
        let half = p.size * if p.mist { 1.0 + t } else { 1.0 };
        let base = (i * 4) as u32;
        for corner in [(-half, -half), (half, -half), (half, half), (-half, half)] {
            positions.push((p.position + right * corner.0 + up * corner.1).to_array());
            colors.push([alpha, alpha, alpha, alpha]);
            uvs.push([
                (corner.0 / half) * 0.5 + 0.5,
                (corner.1 / half) * 0.5 + 0.5,
            ]);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut rebuilt = empty_mesh();
    rebuilt.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    rebuilt.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    rebuilt.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    rebuilt.insert_indices(Indices::U32(indices));
    *mesh = rebuilt;
    commands.entity(entity).insert(Visibility::Visible);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bevy::ecs::system::RunSystemOnce;
    use bevy::time::TimeUpdateStrategy;
    use bevy_shader_kit::WorldGridSpec;
    use bevy_splines::{SplineChannel, SplineSpec};

    use crate::ocean::coast_bake::CoastalGrid;

    use super::*;

    fn plunge_field() -> BakedWaterField {
        let spec = crate::bodies::bake::WaterBakeSpec::new(Vec2::ZERO, Vec2::splat(100.0), 51);
        let river = crate::bodies::bake::RiverSpline::new(
            crate::bodies::WaterBodyId(3),
            SplineSpec::new([
                vec3(40.0, 8.0, 50.0),
                vec3(46.0, 8.0, 50.0),
                vec3(54.0, 0.0, 50.0),
                vec3(70.0, 0.0, 50.0),
            ]),
            SplineChannel::constant(8.0),
            SplineChannel::constant(2.0),
        );
        crate::bodies::bake::bake_water_field(spec, &[river], &[])
    }

    #[test]
    fn a_cascade_becomes_a_spray_emitter() {
        let field = plunge_field();
        assert!(
            field.plunge.iter().any(|p| *p > EMITTER_STRENGTH_FLOOR),
            "the flat foot below a cascade must bake a plunge spike"
        );
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<SprayEmitters>()
            .insert_resource(field);
        app.world_mut()
            .run_system_once(
                |baked: Option<Res<BakedWaterField>>,
                 coastal: Option<Res<CoastalField>>,
                 splashes: Option<Res<RockSplashes>>,
                 emitters: ResMut<SprayEmitters>| {
                    derive_spray_emitters(baked, coastal, splashes, emitters)
                },
            )
            .unwrap();
        let emitters = app.world().resource::<SprayEmitters>();
        assert!(!emitters.points.is_empty(), "the plunge foot must emit spray");
        assert!(emitters.points.len() <= EMITTER_MAX);
    }

    fn sheer_cliff_field() -> CoastalField {
        let side = 64usize;
        let spec = WorldGridSpec::new(UVec2::splat(side as u32), Vec2::ZERO, Vec2::splat(256.0));
        let count = side * side;
        let mut sdf = vec![-1.0f32; count];
        let mut cliff = vec![0.0f32; count];
        let mut normal = vec![Vec2::ZERO; count];
        let mut exposure = vec![0.0f32; count];
        for row in 0..side {
            for column in 33..side {
                let i = row * side + column;
                sdf[i] = 2.0;
                cliff[i] = 1.0;
                normal[i] = Vec2::X;
                exposure[i] = 1.0;
            }
        }
        CoastalField(std::sync::Arc::new(CoastalGrid {
            spec,
            sea_level: 0.0,
            swell_dir: Vec2::NEG_X,
            sdf,
            cliff,
            normal,
            exposure,
        }))
    }

    #[test]
    fn a_sheer_cliff_line_becomes_spray_emitters() {
        let points = cliff_spray_points(&sheer_cliff_field());
        assert!(!points.is_empty(), "an exposed sheer cliff must emit spray");
        assert!(points.len() <= CLIFF_EMITTER_MAX);
        assert!(
            points.iter().all(|p| p.strength > CLIFF_SPRAY_MIN_IMPACT && p.position.x > 132.0),
            "emitters must sit at the seaward foot of the cliff"
        );
    }

    #[test]
    fn a_sheltered_cliff_stays_dry() {
        let mut field = sheer_cliff_field();
        let grid = std::sync::Arc::make_mut(&mut field.0);
        for value in &mut grid.exposure {
            *value = 0.15;
        }
        assert!(cliff_spray_points(&field).is_empty());
    }

    #[test]
    fn spray_only_flies_on_tiers_that_allow_it() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(0.25)))
            .init_resource::<SprayEmitters>()
            .init_resource::<SpraySim>()
            .init_resource::<WaterQualityConfig>()
            .add_systems(Update, advance_spray);
        app.world_mut().resource_mut::<SprayEmitters>().points = vec![SprayEmitter {
            position: Vec3::ZERO,
            strength: 1.0,
        }];
        app.world_mut()
            .resource_mut::<WaterQualityConfig>()
            .waterfall_particles = false;
        app.update();
        assert!(app.world().resource::<SpraySim>().particles.is_empty());
        app.world_mut()
            .resource_mut::<WaterQualityConfig>()
            .waterfall_particles = true;
        for _ in 0..4 {
            app.update();
        }
        assert!(!app.world().resource::<SpraySim>().particles.is_empty());
        assert!(app.world().resource::<SpraySim>().particles.len() <= SPRAY_MAX);
    }
}
