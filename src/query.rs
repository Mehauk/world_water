use bevy::prelude::*;
use crate::WakeSurge;

use crate::bodies::WaterBodyId;
use crate::buoyancy::{BuoyancyWaterSamples, Buoyant, WaterPointSample};

pub const WATER_DENSITY: f32 = 1000.0;
pub const GRAVITY: f32 = 9.81;
pub const SURFACE_WAVE_RANGE: f32 = 40.0;
pub const SPRAY_SPEED: f32 = 1.0;
pub const STAMP_MIN: f32 = 0.01;
const MIN_NORMAL_UP: f32 = 1.0e-3;
const PITCH_RATE: f32 = 4.0;

#[derive(Clone, Copy, Debug)]
pub struct WaterSample {
    pub surface: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub depth: f32,
    pub body: WaterBodyId,
}

#[derive(Default)]
pub struct WaterQuery {
    layers: Vec<Box<dyn Fn(Vec2) -> Option<WaterSample> + Send + Sync>>,
}

impl WaterQuery {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(
        &mut self,
        layer: impl Fn(Vec2) -> Option<WaterSample> + Send + Sync + 'static,
    ) {
        self.layers.push(Box::new(layer));
    }

    pub fn sample(&self, world: Vec2) -> Option<WaterSample> {
        let mut surface = 0.0;
        let mut velocity = Vec3::ZERO;
        let mut depth = f32::MAX;
        let mut slope = Vec2::ZERO;
        let mut body: Option<WaterBodyId> = None;
        for layer in &self.layers {
            if let Some(sample) = layer(world) {
                surface += sample.surface;
                velocity += sample.velocity;
                depth = depth.min(sample.depth);
                if sample.normal.y > MIN_NORMAL_UP {
                    slope += vec2(-sample.normal.x, -sample.normal.z) / sample.normal.y;
                }
                if body.is_none() {
                    body = Some(sample.body);
                }
            }
        }
        let body = body?;
        Some(WaterSample {
            surface,
            normal: vec3(-slope.x, 1.0, -slope.y).normalize(),
            velocity,
            depth,
            body,
        })
    }

    pub fn sample_probes(
        &self,
        buoyant: &Buoyant,
        center: Vec3,
        rotation: Quat,
        samples: &mut BuoyancyWaterSamples,
    ) {
        samples.fit(buoyant.probes.len());
        for (probe, sample) in buoyant.probes.iter().zip(&mut samples.samples) {
            let at = probe.world_position(center, rotation);
            *sample = match self.sample(at.xz()) {
                Some(water) => WaterPointSample {
                    surface_height: Some(water.surface),
                    flow: water.velocity,
                },
                None => WaterPointSample::default(),
            };
        }
    }
}

#[derive(Clone, Debug)]
pub struct FloatingHull {
    pub position: Vec3,
    pub velocity: Vec3,
    pub up: Vec3,
    pub heading: Vec2,
    pub mass: f32,
    pub volume: f32,
    pub hull_height: f32,
    pub drag_coefficient: f32,
}

impl FloatingHull {
    pub fn new(mass: f32, volume: f32) -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            up: Vec3::Y,
            heading: Vec2::X,
            mass,
            volume,
            hull_height: 1.0,
            drag_coefficient: 50.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct HullEmission {
    pub stamp: Option<(Vec2, f32)>,
    pub particle: Option<(Vec2, Vec2)>,
    pub wake: Option<WakeSurge>,
}

pub fn step_hull(
    hull: &mut FloatingHull,
    query: &WaterQuery,
    player: Option<Vec2>,
    dt: f32,
) -> HullEmission {
    let mut emission = HullEmission::default();
    let mut force = vec3(0.0, -hull.mass * GRAVITY, 0.0);
    let mut flow = Vec3::ZERO;
    if let Some(sample) = query.sample(hull.position.xz()) {
        let bottom = hull.position.y - hull.hull_height * 0.5;
        let submerged = ((sample.surface - bottom) / hull.hull_height).clamp(0.0, 1.0);
        force.y += WATER_DENSITY * GRAVITY * hull.volume * submerged;
        flow = sample.velocity;
        let blend = (dt * PITCH_RATE).min(1.0);
        hull.up = hull.up.lerp(sample.normal, blend).normalize();
    }
    let relative = hull.velocity - flow;
    force -= hull.drag_coefficient * relative;
    hull.velocity += force * (dt / hull.mass);
    hull.position += hull.velocity * dt;

    let planar = hull.position.xz();
    let near_player = player.is_some_and(|p| planar.distance(p) < SURFACE_WAVE_RANGE);
    if near_player {
        let stamp = -hull.velocity.y * hull.mass / 1000.0;
        if stamp.abs() > STAMP_MIN {
            emission.stamp = Some((planar, stamp));
        }
        let slip = hull.velocity.xz() - flow.xz();
        if slip.length() > SPRAY_SPEED {
            let bow = planar + hull.heading;
            emission.particle = Some((bow, -hull.heading * slip.length() * 0.05));
        }
    } else {
        let speed = hull.velocity.xz().length();
        if speed > SPRAY_SPEED {
            emission.wake = Some(WakeSurge {
                position: planar,
                direction: hull.heading,
                speed,
                initial_speed: speed,
                age: 0.0,
                lifetime: 20.0,
                beam: 0.3,
                length: 8.0,
                gain: 0.5,
                full_speed: 6.0,
                pad0: 0.0,
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            });
        }
    }
    emission
}

pub fn submerged_at(camera: Vec3, query: &WaterQuery) -> Option<(f32, WaterBodyId)> {
    let sample = query.sample(camera.xz())?;
    if camera.y < sample.surface {
        Some((sample.surface - camera.y, sample.body))
    } else {
        None
    }
}

pub fn beer_lambert(extinction: Vec3, depth: f32) -> Vec3 {
    (-extinction * depth).exp()
}

pub fn light_shaft_intensity(depth: f32, sun_dot_view: f32, anisotropy: f32, range: f32) -> f32 {
    sun_dot_view.max(0.0).powf(anisotropy.max(1.0)) * (-depth / range.max(0.1)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simulation::surface_waves::{SurfaceWaveField, SurfaceWaveParams};

    #[test]
    fn the_mountain_lake_diving_transition_reads_its_own_body() {
        let mut query = WaterQuery::new();
        query.push(|_| {
            Some(WaterSample {
                surface: 40.0,
                normal: Vec3::Y,
                velocity: Vec3::ZERO,
                depth: 12.0,
                body: WaterBodyId(3),
            })
        });
        let diving = submerged_at(vec3(0.0, 35.0, 0.0), &query)
            .expect("a camera below the +40 m surface is submerged");
        assert!((diving.0 - 5.0).abs() < 1.0e-5);
        assert_eq!(diving.1, WaterBodyId(3));
        assert!(submerged_at(vec3(0.0, 45.0, 0.0), &query).is_none());
    }

    #[test]
    fn the_sampled_normal_comes_from_the_layers_not_a_re_sample() {
        let mut query = WaterQuery::new();
        query.push(|_| {
            Some(WaterSample {
                surface: 0.0,
                normal: vec3(-0.5, 1.0, 0.25).normalize(),
                velocity: Vec3::ZERO,
                depth: 2.0,
                body: WaterBodyId::OCEAN,
            })
        });
        let sample = query
            .sample(Vec2::new(3.0, 4.0))
            .expect("one layer of water");
        assert!(
            sample.normal.x < -0.4 && sample.normal.z > 0.15 && sample.normal.y > 0.8,
            "the layer's own lean survives: {:?}",
            sample.normal
        );
        let mut two_layers = WaterQuery::new();
        two_layers.push(|_| {
            Some(WaterSample {
                surface: 0.0,
                normal: vec3(-0.25, 1.0, 0.0).normalize(),
                velocity: Vec3::ZERO,
                depth: 2.0,
                body: WaterBodyId::OCEAN,
            })
        });
        two_layers.push(|_| {
            Some(WaterSample {
                surface: 0.1,
                normal: vec3(-0.25, 1.0, 0.0).normalize(),
                velocity: Vec3::ZERO,
                depth: 1.0,
                body: WaterBodyId::OCEAN,
            })
        });
        let stacked = two_layers.sample(Vec2::ZERO).expect("two layers of water");
        assert!(
            stacked.normal.x < -0.4,
            "stacked slopes add: {:?}",
            stacked.normal
        );
    }

    #[test]
    fn light_shafts_decay_with_depth_and_face_the_sun() {
        let t = beer_lambert(vec3(0.5, 1.0, 2.0), 3.0);
        assert!(t.z < t.y && t.y < t.x && t.x > 0.0 && t.x < 1.0);
        let near = light_shaft_intensity(1.0, 0.9, 8.0, 12.0);
        let far = light_shaft_intensity(10.0, 0.9, 8.0, 12.0);
        let away = light_shaft_intensity(1.0, -0.5, 8.0, 12.0);
        assert!(near > far && near > away && away >= 0.0);
    }

    fn flowing(water: Vec3, surface: f32) -> WaterQuery {
        let mut query = WaterQuery::new();
        query.push(move |_| {
            Some(WaterSample {
                surface,
                normal: Vec3::Y,
                velocity: water,
                depth: 5.0,
                body: WaterBodyId::OCEAN,
            })
        });
        query
    }

    #[test]
    fn the_hull_drifts_downstream_with_the_flow() {
        let query = flowing(vec3(1.0, 0.0, 0.0), 0.0);
        let mut hull = FloatingHull::new(500.0, 1.0);
        for _ in 0..3600 {
            step_hull(&mut hull, &query, None, 1.0 / 60.0);
        }
        assert!(
            hull.velocity.x > 0.9,
            "the hull matches the current: {}",
            hull.velocity.x
        );
        assert!(hull.position.x > 10.0, "the hull drifted: {}", hull.position.x);
        assert!(hull.position.y.abs() < 0.1, "the hull floats level: {}", hull.position.y);
    }

    #[test]
    fn the_hull_pitches_with_the_wave_slope() {
        let mut query = WaterQuery::new();
        query.push(|p| {
            Some(WaterSample {
                surface: 0.2 * p.x,
                normal: vec3(-0.2, 2.0, 0.0).normalize(),
                velocity: Vec3::ZERO,
                depth: 5.0,
                body: WaterBodyId::OCEAN,
            })
        });
        let mut hull = FloatingHull::new(500.0, 1.0);
        for _ in 0..60 {
            step_hull(&mut hull, &query, None, 1.0 / 60.0);
        }
        assert!(hull.up.x < -0.05, "the hull pitches up the slope: {:?}", hull.up);
    }

    #[test]
    fn the_hull_stamps_only_near_the_player() {
        let query = flowing(Vec3::ZERO, 0.0);
        let mut hull = FloatingHull::new(500.0, 1.0);
        hull.velocity.y = -2.0;
        let near = step_hull(&mut hull, &query, Some(Vec2::new(10.0, 0.0)), 1.0 / 60.0);
        assert!(near.stamp.is_some(), "a bobbing hull stamps the surface wave field");
        let (stamp_pos, strength) = near.stamp.unwrap();
        assert!(strength > 0.5, "a descending hull pushes water up: {strength}");
        assert!((stamp_pos.x - 0.0).abs() < 0.1);
        hull.velocity.y = -2.0;
        let far = step_hull(&mut hull, &query, Some(Vec2::new(100.0, 0.0)), 1.0 / 60.0);
        assert!(far.stamp.is_none(), "beyond 40m the hull stops stamping");
    }

    #[test]
    fn the_hull_emits_spray_nearby_and_wake_afar() {
        let query = flowing(Vec3::ZERO, 0.0);
        let mut hull = FloatingHull::new(500.0, 1.0);
        hull.velocity.x = 5.0;
        let near = step_hull(&mut hull, &query, Some(Vec2::new(5.0, 0.0)), 1.0 / 60.0);
        assert!(near.particle.is_some(), "fast slip throws bow spray");
        assert!(near.wake.is_none());
        hull.velocity.x = 5.0;
        let far = step_hull(&mut hull, &query, None, 1.0 / 60.0);
        let wake = far.wake.expect("a distant hull leaves an analytical wake");
        assert!((wake.speed - 5.0).abs() < 0.1);
        assert_eq!(wake.direction, Vec2::X);
    }

    #[test]
    fn the_hull_ripples_round_a_walled_obstacle() {
        let mut field = SurfaceWaveField::new(32, SurfaceWaveParams::default());
        for y in 0..28 {
            field.set_boundary(16, y, true);
        }
        let query = flowing(Vec3::ZERO, 0.0);
        let mut hull = FloatingHull::new(500.0, 1.0);
        hull.position = vec3(8.0, 0.0, 16.0);
        hull.velocity.y = -2.0;
        let emission = step_hull(&mut hull, &query, Some(Vec2::new(8.0, 16.0)), 1.0 / 60.0);
        let (stamp_pos, strength) = emission.stamp.expect("the hull stamps where it is");
        field.stamp(stamp_pos.x as usize, stamp_pos.y as usize, strength);
        let mut beyond = 0.0f32;
        for _ in 0..300 {
            field.step();
            beyond = beyond.max(field.sample(IVec2::new(24, 16)));
        }
        assert!(
            beyond > 1.0e-3,
            "the ripple diffracts around the wall: {beyond}"
        );
    }
}
