use bevy::prelude::*;

const CHEST_SHARE: f32 = 0.75;
const ADDED_MASS_COEFFICIENT: f32 = 0.5;

#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct BuoyancyProbe {
    pub local_offset: Vec3,
    pub radius: f32,
    pub weight: f32,
}

impl BuoyancyProbe {
    pub fn new(local_offset: Vec3, radius: f32, weight: f32) -> Self {
        Self {
            local_offset,
            radius,
            weight,
        }
    }

    pub fn world_position(&self, center: Vec3, rotation: Quat) -> Vec3 {
        center + rotation * self.local_offset
    }
}

pub fn submerged_fraction(surface_height: Option<f32>, probe_y: f32, radius: f32) -> f32 {
    let Some(surface) = surface_height else {
        return 0.0;
    };
    if radius <= 0.0 {
        return 0.0;
    }
    ((surface - (probe_y - radius)) / (radius * 2.0)).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterPointSample {
    pub surface_height: Option<f32>,
    pub flow: Vec3,
}

#[derive(Component, Default, Debug)]
pub struct BuoyancyWaterSamples {
    pub samples: Vec<WaterPointSample>,
}

impl BuoyancyWaterSamples {
    pub fn fit(&mut self, probe_count: usize) {
        self.samples
            .resize(probe_count, WaterPointSample::default());
    }

    pub fn wetness(&self, probes: &[BuoyancyProbe], center: Vec3, rotation: Quat) -> f32 {
        let total: f32 = probes.iter().map(|probe| probe.weight).sum();
        if total <= 0.0 {
            return 0.0;
        }
        probes
            .iter()
            .zip(&self.samples)
            .map(|(probe, sample)| {
                let probe_y = probe.world_position(center, rotation).y;
                probe.weight * submerged_fraction(sample.surface_height, probe_y, probe.radius)
            })
            .sum::<f32>()
            / total
    }
}

#[derive(Component, Clone, Debug)]
pub struct Buoyant {
    pub enabled: bool,
    pub lift_enabled: bool,
    pub density_ratio: f32,
    pub added_mass_coefficient: f32,
    pub linear_drag: Vec3,
    pub quadratic_drag: Vec3,
    pub angular_drag: f32,
    pub probes: Vec<BuoyancyProbe>,
}

impl Default for Buoyant {
    fn default() -> Self {
        Self {
            enabled: true,
            lift_enabled: true,
            density_ratio: 1.25,
            added_mass_coefficient: ADDED_MASS_COEFFICIENT,
            linear_drag: Vec3::splat(0.9),
            quadratic_drag: Vec3::splat(0.15),
            angular_drag: 3.0,
            probes: vec![BuoyancyProbe::new(Vec3::ZERO, 0.5, 1.0)],
        }
    }
}

impl Buoyant {
    pub fn with_probes(probes: Vec<BuoyancyProbe>) -> Self {
        Self {
            probes: normalize_weights(probes),
            ..default()
        }
    }

    pub fn capsule(radius: f32, half_height: f32, density_ratio: f32) -> Self {
        let chest = (half_height - radius).max(0.0);
        Self::with_probes(vec![
            BuoyancyProbe::new(Vec3::Y * chest, radius, CHEST_SHARE),
            BuoyancyProbe::new(Vec3::NEG_Y * chest, radius, 1.0 - CHEST_SHARE),
        ])
        .floating(density_ratio)
    }

    pub fn box_pontoons(half_extents: Vec3, density_ratio: f32) -> Self {
        let radius = half_extents.y.max(0.05);
        let reach = Vec3::new(half_extents.x.max(0.0), 0.0, half_extents.z.max(0.0));
        let mut probes = Vec::new();
        for lengthwise in [-1.0, 1.0] {
            for athwart in [-1.0, 1.0] {
                probes.push(BuoyancyProbe::new(
                    Vec3::new(lengthwise * reach.x, 0.0, athwart * reach.z),
                    radius,
                    0.25,
                ));
            }
        }
        Self::with_probes(probes).floating(density_ratio)
    }

    pub fn floating(mut self, density_ratio: f32) -> Self {
        self.enabled = true;
        self.lift_enabled = true;
        self.density_ratio = density_ratio;
        self
    }

    pub fn ashore(mut self) -> Self {
        self.enabled = false;
        self
    }

    pub fn with_drag(mut self, linear: Vec3, quadratic: Vec3, angular: f32) -> Self {
        self.linear_drag = linear;
        self.quadratic_drag = quadratic;
        self.angular_drag = angular;
        self
    }

    pub fn with_added_mass(mut self, coefficient: f32) -> Self {
        self.added_mass_coefficient = coefficient;
        self
    }

    pub fn wetness(&self, samples: &BuoyancyWaterSamples, center: Vec3, rotation: Quat) -> f32 {
        samples.wetness(&self.probes, center, rotation)
    }
}

fn normalize_weights(mut probes: Vec<BuoyancyProbe>) -> Vec<BuoyancyProbe> {
    let total: f32 = probes.iter().map(|probe| probe.weight.max(0.0)).sum();
    if total > 0.0 {
        for probe in &mut probes {
            probe.weight = probe.weight.max(0.0) / total;
        }
    }
    probes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_probe_reads_dry_above_the_surface() {
        assert_eq!(submerged_fraction(None, 0.0, 0.5), 0.0);
        assert_eq!(
            submerged_fraction(Some(1.0), 2.0, 0.5),
            0.0,
            "clearly above"
        );
        assert_eq!(
            submerged_fraction(Some(-1.0), -2.0, 0.5),
            1.0,
            "clearly below"
        );
        assert_eq!(submerged_fraction(Some(0.0), 0.0, 0.5), 0.5, "straddling");
        assert_eq!(
            submerged_fraction(Some(0.0), 0.0, 0.0),
            0.0,
            "a point probes nothing"
        );
    }

    #[test]
    fn probe_weights_are_normalized_to_one() {
        let buoyant = Buoyant::with_probes(vec![
            BuoyancyProbe::new(Vec3::ZERO, 0.5, 3.0),
            BuoyancyProbe::new(Vec3::Y, 0.5, 1.0),
        ]);
        assert!((buoyant.probes[0].weight - 0.75).abs() < 1e-6);
        assert!((buoyant.probes[1].weight - 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_capsule_carries_most_of_its_lift_in_the_chest() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24);
        assert_eq!(buoyant.probes.len(), 2);
        assert!(
            buoyant.probes[0].local_offset.y > 0.0,
            "the fat probe rides high"
        );
        assert!(buoyant.probes[0].weight > buoyant.probes[1].weight);
        assert!(buoyant.lift_enabled);
    }

    #[test]
    fn a_box_probes_every_corner() {
        let buoyant = Buoyant::box_pontoons(Vec3::splat(0.3), 1.4);
        assert_eq!(buoyant.probes.len(), 4);
        for probe in &buoyant.probes {
            assert!(
                (probe.radius - 0.3).abs() < 1e-6,
                "draft follows the height"
            );
            assert!((probe.weight - 0.25).abs() < 1e-6);
        }
        let spread = buoyant
            .probes
            .iter()
            .map(|probe| probe.local_offset.x)
            .collect::<Vec<_>>();
        assert!(spread.iter().any(|x| *x > 0.0) && spread.iter().any(|x| *x < 0.0));
    }

    #[test]
    fn lift_and_the_whole_solver_switch_off_in_stages() {
        let mut ballasted = Buoyant::capsule(0.45, 0.9, 1.24);
        ballasted.lift_enabled = false;
        assert!(ballasted.enabled, "a sinking body still feels the water");
        assert!(!ballasted.lift_enabled, "but it gets no free lift");

        let ashore = ballasted.ashore();
        assert!(!ashore.enabled, "dry shoes feel nothing at all");
    }

    #[test]
    fn wetness_averages_the_probes_by_weight() {
        let buoyant = Buoyant::capsule(0.45, 0.9, 1.24);
        let samples = BuoyancyWaterSamples {
            samples: vec![
                WaterPointSample {
                    surface_height: Some(0.0),
                    flow: Vec3::ZERO,
                },
                WaterPointSample {
                    surface_height: Some(0.0),
                    flow: Vec3::ZERO,
                },
            ],
        };
        let wet = buoyant.wetness(&samples, Vec3::ZERO, Quat::IDENTITY);
        assert!(wet > 0.0 && wet < 1.0, "half in, half out reads between");

        let dry = BuoyancyWaterSamples::default();
        assert_eq!(buoyant.wetness(&dry, Vec3::ZERO, Quat::IDENTITY), 0.0);
    }
}
