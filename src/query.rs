use bevy::prelude::*;

use crate::bodies::WaterBodyId;
use crate::buoyancy::{BuoyancyWaterSamples, Buoyant, WaterPointSample};

const MIN_NORMAL_UP: f32 = 1.0e-3;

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
    use crate::buoyancy::BuoyancyProbe;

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

    fn sloped() -> WaterQuery {
        let mut query = WaterQuery::new();
        query.push(|at| {
            Some(WaterSample {
                surface: at.x * 0.5,
                normal: Vec3::Y,
                velocity: Vec3::X,
                depth: 5.0,
                body: WaterBodyId::OCEAN,
            })
        });
        query
    }

    #[test]
    fn every_probe_reads_the_water_at_its_own_station() {
        let buoyant = Buoyant::with_probes(vec![
            BuoyancyProbe::new(Vec3::ZERO, 0.4, 0.5),
            BuoyancyProbe::new(Vec3::X * 4.0, 0.4, 0.5),
        ]);
        let mut samples = BuoyancyWaterSamples::default();
        sloped().sample_probes(&buoyant, Vec3::ZERO, Quat::IDENTITY, &mut samples);
        let heights: Vec<f32> = samples
            .samples
            .iter()
            .map(|sample| sample.surface_height.unwrap())
            .collect();
        assert_eq!(heights, vec![0.0, 2.0], "the stations read along the slope");
        assert_eq!(samples.samples[0].flow, Vec3::X, "and the current with it");
    }

    #[test]
    fn a_probe_over_dry_ground_reads_nothing() {
        let buoyant = Buoyant::with_probes(vec![BuoyancyProbe::new(Vec3::ZERO, 0.4, 1.0)]);
        let mut samples = BuoyancyWaterSamples::default();
        WaterQuery::new().sample_probes(&buoyant, Vec3::ZERO, Quat::IDENTITY, &mut samples);
        assert_eq!(samples.samples.len(), 1);
        assert_eq!(samples.samples[0].surface_height, None);
    }
}
