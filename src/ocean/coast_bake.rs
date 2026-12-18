use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_shader_kit::{WorldField, WorldGridSpec};
use half::f16;

use crate::SeaBed;
use crate::bodies::bake::distance_transform;
use crate::render::{
    COAST_CLAPOTIS_GAIN, COAST_SLOPE_CEILING, COAST_SLOPE_FLOOR, COAST_WOBBLE, WaterCoast,
};

pub const COAST_CLIFF_REACH: f32 = 16.0;
pub const COAST_CLAPOTIS_DECAY: f32 = 14.0;
pub const COAST_REFRACT_RANGE: f32 = 40.0;
pub const COAST_REBAKE_TIDE_STEP: f32 = 0.15;
pub const COAST_REBAKE_SWELL_STEP: f32 = 0.35;
pub const CLIFF_SPRAY_MIN_CLIFF: f32 = 0.55;
pub const CLIFF_SPRAY_MIN_IMPACT: f32 = 0.5;
pub const CLIFF_SPRAY_REACH: f32 = 4.0;

const CLIFF_BAND: f32 = 3.0;
const CLIFF_PROBE: f32 = 4.0;
const CLIFF_SLOPE_LOW: f32 = 0.3;
const CLIFF_SLOPE_HIGH: f32 = 0.7;
const SMOOTH_RADIUS_M: f32 = 10.0;
const SHELTER_FAN: [f32; 5] = [-0.5236, -0.2618, 0.0, 0.2618, 0.5236];
const SHELTER_REACH: f32 = 150.0;
const SHELTER_MIN: f32 = 0.15;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoastSample {
    pub sdf: f32,
    pub cliff: f32,
    pub normal: Vec2,
    pub exposure: f32,
}

#[derive(Clone, Debug)]
pub struct CoastalGrid {
    pub spec: WorldGridSpec,
    pub sea_level: f32,
    pub swell_dir: Vec2,
    pub sdf: Vec<f32>,
    pub cliff: Vec<f32>,
    pub normal: Vec<Vec2>,
    pub exposure: Vec<f32>,
}

impl CoastalGrid {
    fn side(&self) -> usize {
        self.spec.resolution.x.min(self.spec.resolution.y) as usize
    }

    pub fn sample_at(&self, world: Vec2) -> CoastSample {
        let n = self.side();
        let pos = (world - self.spec.bounds_min) / self.spec.cell - Vec2::splat(0.5);
        let clamped = pos.clamp(Vec2::ZERO, Vec2::splat((n - 1) as f32));
        let low = clamped.floor();
        let high = (low + Vec2::ONE).min(Vec2::splat((n - 1) as f32));
        let weight = clamped - low;
        let at = |p: Vec2| p.y as usize * n + p.x as usize;
        let mix = |a: usize, b: usize, c: usize, d: usize| {
            let near = self.sdf[a] + (self.sdf[b] - self.sdf[a]) * weight.x;
            let far = self.sdf[c] + (self.sdf[d] - self.sdf[c]) * weight.x;
            near + (far - near) * weight.y
        };
        let (a, b, c, d) = (at(low), at(vec2(high.x, low.y)), at(vec2(low.x, high.y)), at(high));
        let sdf = mix(a, b, c, d);
        let cliff = mix_cliff(self, a, b, c, d, weight);
        let nx = mix_normal(self, a, b, c, d, weight, 0);
        let ny = mix_normal(self, a, b, c, d, weight, 1);
        let exposure = mix_exposure(self, a, b, c, d, weight);
        CoastSample {
            sdf,
            cliff,
            normal: vec2(nx, ny),
            exposure,
        }
    }

    pub fn map_image(&self) -> Image {
        let mut data = Vec::with_capacity(self.sdf.len() * 8);
        for i in 0..self.sdf.len() {
            let angle = self.normal[i].y.atan2(self.normal[i].x);
            for value in [self.sdf[i], self.cliff[i], angle, self.exposure[i]] {
                data.extend(f16::from_f32(value).to_le_bytes());
            }
        }
        let resolution = self.spec.resolution;
        let mut image = Image::new(
            Extent3d {
                width: resolution.x,
                height: resolution.y,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = crate::simulation::terrain_sampler();
        image
    }
}

fn mix_cliff(grid: &CoastalGrid, a: usize, b: usize, c: usize, d: usize, w: Vec2) -> f32 {
    let near = grid.cliff[a] + (grid.cliff[b] - grid.cliff[a]) * w.x;
    let far = grid.cliff[c] + (grid.cliff[d] - grid.cliff[c]) * w.x;
    near + (far - near) * w.y
}

fn mix_normal(grid: &CoastalGrid, a: usize, b: usize, c: usize, d: usize, w: Vec2, axis: usize) -> f32 {
    let pick = |i: usize| if axis == 0 { grid.normal[i].x } else { grid.normal[i].y };
    let near = pick(a) + (pick(b) - pick(a)) * w.x;
    let far = pick(c) + (pick(d) - pick(c)) * w.x;
    near + (far - near) * w.y
}

fn mix_exposure(grid: &CoastalGrid, a: usize, b: usize, c: usize, d: usize, w: Vec2) -> f32 {
    let near = grid.exposure[a] + (grid.exposure[b] - grid.exposure[a]) * w.x;
    let far = grid.exposure[c] + (grid.exposure[d] - grid.exposure[c]) * w.x;
    near + (far - near) * w.y
}

#[derive(Clone, Debug, Resource)]
pub struct CoastalField(pub Arc<CoastalGrid>);

impl CoastalField {
    pub fn sample_at(&self, world: Vec2) -> CoastSample {
        self.0.sample_at(world)
    }

    pub fn map_image(&self) -> Image {
        self.0.map_image()
    }

    pub fn world_field(&self) -> WorldField {
        WorldField {
            bounds_min: self.0.spec.bounds_min,
            inv_size: self.0.spec.inv_size,
        }
    }
}

pub fn bake_coastal_field(
    bed: &dyn SeaBed,
    sea_level: f32,
    swell_dir: Vec2,
    spec: WorldGridSpec,
) -> CoastalField {
    let n = spec.resolution.x.min(spec.resolution.y) as usize;
    let count = n * n;
    let center = |i: usize| -> Vec2 {
        let column = (i % n) as f32;
        let row = (i / n) as f32;
        spec.bounds_min + (Vec2::new(column, row) + Vec2::splat(0.5)) * spec.cell
    };
    let wet: Vec<bool> = (0..count)
        .map(|i| {
            let at = center(i);
            bed.spill_height(at.x, at.y) <= sea_level
        })
        .collect();
    let dry: Vec<bool> = wet.iter().map(|wet| !wet).collect();
    let to_land = distance_transform(&dry, n, spec.cell);
    let to_sea = distance_transform(&wet, n, spec.cell);
    let sdf: Vec<f32> = (0..count)
        .map(|i| if wet[i] { to_land[i] } else { -to_sea[i] })
        .collect();
    let radius = (SMOOTH_RADIUS_M / spec.cell.x.max(0.01)).round() as usize;
    let smooth = box_blur(&box_blur(&sdf, n, radius.max(1)), n, radius.max(1));
    let mut normal = vec![Vec2::ZERO; count];
    for row in 0..n {
        for column in 0..n {
            let i = row * n + column;
            let west = smooth[row * n + column.saturating_sub(1)];
            let east = smooth[row * n + (column + 1).min(n - 1)];
            let south = smooth[row.saturating_sub(1) * n + column];
            let north = smooth[(row + 1).min(n - 1) * n + column];
            let grad = vec2(east - west, north - south);
            if grad.length_squared() > 1.0e-8 {
                normal[i] = grad.normalize();
            }
        }
    }
    let band = CLIFF_BAND.max(spec.cell.x * 1.5);
    let probe = CLIFF_PROBE.max(spec.cell.x);
    let cliff_raw: Vec<f32> = (0..count)
        .map(|i| {
            if sdf[i].abs() >= band || normal[i] == Vec2::ZERO {
                return 0.0;
            }
            let at = center(i);
            let inland = bed.ground_height(at.x - normal[i].x * probe, at.y - normal[i].y * probe);
            let offshore = bed.ground_height(at.x + normal[i].x * probe, at.y + normal[i].y * probe);
            let steep = (inland - offshore) / (2.0 * probe);
            bevy_shader_kit::smoothstep(CLIFF_SLOPE_LOW, CLIFF_SLOPE_HIGH, steep)
        })
        .collect();
    let cliff = box_blur(&dilate(&dilate(&cliff_raw, n, 3), n, 3), n, 2);
    let upwind = -swell_dir.try_normalize().unwrap_or(Vec2::Y);
    let step = (spec.cell.x * 1.5).max(1.0);
    let exposure: Vec<f32> = (0..count)
        .map(|i| {
            if !wet[i] {
                return 1.0;
            }
            let at = center(i);
            let mut clear = 0.0;
            for angle in SHELTER_FAN {
                let dir = rotate(upwind, angle);
                let mut blocked = false;
                let mut t = step;
                while t <= SHELTER_REACH {
                    let probe = at + dir * t;
                    if bed.spill_height(probe.x, probe.y) > sea_level {
                        blocked = true;
                        break;
                    }
                    t += step;
                }
                if !blocked {
                    clear += 1.0;
                }
            }
            SHELTER_MIN + (1.0 - SHELTER_MIN) * clear / SHELTER_FAN.len() as f32
        })
        .collect();
    CoastalField(Arc::new(CoastalGrid {
        spec,
        sea_level,
        swell_dir,
        sdf,
        cliff,
        normal,
        exposure,
    }))
}

pub fn coastal_rebake_needed(field: &CoastalField, sea_level: f32, swell_dir: Vec2) -> bool {
    let baked = field.0.sea_level - sea_level;
    baked.abs() > COAST_REBAKE_TIDE_STEP
        || field.0.swell_dir.angle_to(swell_dir) > COAST_REBAKE_SWELL_STEP
}

fn dilate(values: &[f32], n: usize, radius: usize) -> Vec<f32> {
    let mut rows = vec![0.0f32; values.len()];
    for row in 0..n {
        for column in 0..n {
            let mut best: f32 = 0.0;
            for offset in -(radius as i32)..=(radius as i32) {
                let neighbour = (column as i32 + offset).clamp(0, n as i32 - 1) as usize;
                best = best.max(values[row * n + neighbour]);
            }
            rows[row * n + column] = best;
        }
    }
    let mut both = vec![0.0f32; values.len()];
    for column in 0..n {
        for row in 0..n {
            let mut best: f32 = 0.0;
            for offset in -(radius as i32)..=(radius as i32) {
                let neighbour = (row as i32 + offset).clamp(0, n as i32 - 1) as usize;
                best = best.max(rows[neighbour * n + column]);
            }
            both[row * n + column] = best;
        }
    }
    both
}

fn rotate(v: Vec2, angle: f32) -> Vec2 {
    let (s, c) = angle.sin_cos();
    vec2(c * v.x - s * v.y, s * v.x + c * v.y)
}

fn box_blur(values: &[f32], n: usize, radius: usize) -> Vec<f32> {
    let mut rows = vec![0.0f32; values.len()];
    for row in 0..n {
        for column in 0..n {
            let mut sum = 0.0;
            let mut taken = 0.0;
            for offset in -(radius as i32)..=(radius as i32) {
                let neighbour = (column as i32 + offset).clamp(0, n as i32 - 1) as usize;
                sum += values[row * n + neighbour];
                taken += 1.0;
            }
            rows[row * n + column] = sum / taken;
        }
    }
    let mut both = vec![0.0f32; values.len()];
    for column in 0..n {
        for row in 0..n {
            let mut sum = 0.0;
            let mut taken = 0.0;
            for offset in -(radius as i32)..=(radius as i32) {
                let neighbour = (row as i32 + offset).clamp(0, n as i32 - 1) as usize;
                sum += rows[neighbour * n + column];
                taken += 1.0;
            }
            both[row * n + column] = sum / taken;
        }
    }
    both
}

pub fn coast_swash_baked_at(
    field: &CoastalField,
    bed: &dyn SeaBed,
    sea_level: f32,
    coast: &WaterCoast,
    x: f32,
    z: f32,
    time: f32,
) -> f32 {
    let at = vec2(x, z);
    let shore = field.sample_at(at);
    let rest_depth = sea_level - bed.ground_height(x, z);
    let depth = rest_depth.max(0.0);
    let cliff = shore.cliff * (-shore.sdf.max(0.0) / COAST_CLIFF_REACH).exp();
    let slope = (depth / shore.sdf.max(0.5))
        .max(COAST_SLOPE_FLOOR)
        .min(COAST_SLOPE_CEILING);
    let refract = 1.0 - bevy_shader_kit::smoothstep(0.0, COAST_REFRACT_RANGE, shore.sdf);
    let travel = coast
        .swell_dir
        .lerp(-shore.normal, refract)
        .try_normalize()
        .unwrap_or(coast.swell_dir);
    let wobble = at.dot(COAST_WOBBLE) + time * 0.13;
    let phase = coast.shoal_phase(depth, slope) + coast.omega() * time + 0.4 * wobble.sin();
    let skew = coast.break_skew(rest_depth);
    let band = coast.lap_band(rest_depth) * (1.0 - cliff);
    let lap = coast.swash_amplitude * shore.exposure * band * coast.crest(phase, skew);
    let impact = shore.exposure
        * cliff
        * coast.swell_dir.dot(-shore.normal).clamp(0.1, 1.0);
    let k = coast.wavenumber(depth);
    let decay = (-shore.sdf.max(0.0) / COAST_CLAPOTIS_DECAY).exp();
    let reflected = coast.swell_dir - 2.0 * coast.swell_dir.dot(shore.normal) * shore.normal;
    let incident = -(k * at.dot(travel) - coast.omega() * time).sin();
    let bounce = -(k * at.dot(reflected) - coast.omega() * time).sin();
    let clap = (incident + bounce) * decay;
    let standing = COAST_CLAPOTIS_GAIN * coast.swash_amplitude * impact * clap;
    lap + standing
}

#[cfg(test)]
mod tests {
    use super::*;

    struct HalfSpace;

    impl SeaBed for HalfSpace {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            if x < 0.0 { 1.0 } else { -1.0 }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::splat(2.0)
        }
    }

    struct Step;

    impl SeaBed for Step {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            if x < 0.0 { 6.0 } else { -1.0 }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::splat(2.0)
        }
    }

    struct Ramp;

    impl SeaBed for Ramp {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            if x < 0.0 { (-x * 0.2 - 1.0).min(4.0) } else { -1.0 }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::splat(2.0)
        }
    }

    struct Island;

    impl SeaBed for Island {
        fn ground_height(&self, x: f32, z: f32) -> f32 {
            if Vec2::new(x, z).length() < 30.0 { 4.0 } else { -1.0 }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::splat(2.0)
        }
    }

    fn spec() -> WorldGridSpec {
        WorldGridSpec::new(UVec2::splat(128), Vec2::splat(-128.0), Vec2::splat(256.0))
    }

    #[test]
    fn the_shore_distance_is_signed_and_points_seaward() {
        let field = bake_coastal_field(&HalfSpace, 0.0, Vec2::X, spec());
        let sea = field.sample_at(vec2(20.0, 0.0));
        let land = field.sample_at(vec2(-20.0, 0.0));
        assert!(
            (sea.sdf - 20.0).abs() < 3.0,
            "seaward distance reads positive: {}",
            sea.sdf
        );
        assert!(
            (land.sdf + 20.0).abs() < 3.0,
            "inland distance reads negative: {}",
            land.sdf
        );
        assert!(
            sea.normal.dot(Vec2::X) > 0.9,
            "the shore normal faces the sea: {:?}",
            sea.normal
        );
    }

    #[test]
    fn a_step_bakes_a_cliff_and_a_ramp_does_not() {
        let step = bake_coastal_field(&Step, 0.0, Vec2::X, spec());
        let ramp = bake_coastal_field(&Ramp, 0.0, Vec2::X, spec());
        let at = vec2(4.0, 0.0);
        assert!(
            step.sample_at(at).cliff > 0.8,
            "a sheer face bakes a full cliff: {}",
            step.sample_at(at).cliff
        );
        assert!(
            ramp.sample_at(at).cliff < 0.2,
            "a gentle ramp bakes no cliff: {}",
            ramp.sample_at(at).cliff
        );
    }

    #[test]
    fn an_island_shelters_its_leeward_side() {
        let field = bake_coastal_field(&Island, 0.0, Vec2::X, spec());
        let windward = field.sample_at(vec2(-60.0, 0.0));
        let leeward = field.sample_at(vec2(60.0, 0.0));
        assert!(
            windward.exposure > 0.9,
            "the windward sea sees full swell: {}",
            windward.exposure
        );
        assert!(
            leeward.exposure < 0.4,
            "the island shadows its leeward sea: {}",
            leeward.exposure
        );
    }

    #[test]
    fn the_map_image_round_trips_the_baked_channels() {
        let field = bake_coastal_field(&HalfSpace, 0.0, Vec2::X, spec());
        let image = field.map_image();
        let bytes = image.data.as_ref().expect("the map carries pixels");
        assert_eq!(bytes.len(), 128 * 128 * 8);
        let column = ((20.0 + 128.0) / 2.0) as usize;
        let row = ((0.0 + 128.0) / 2.0) as usize;
        let slot = (row * 128 + column) * 8;
        let sdf = f16::from_le_bytes([bytes[slot], bytes[slot + 1]]).to_f32();
        assert!((sdf - 20.0).abs() < 3.0, "the sdf survives the round trip: {sdf}");
    }

    #[test]
    fn the_baked_swash_shelters_where_the_field_shelters() {
        let field = bake_coastal_field(&Island, 0.0, Vec2::X, spec());
        let coast = WaterCoast {
            swell_dir: Vec2::X,
            ..default()
        };
        let open = coast_swash_baked_at(&field, &Island, 0.0, &coast, -60.0, 0.0, 1.3);
        let shadow = coast_swash_baked_at(&field, &Island, 0.0, &coast, 60.0, 0.0, 1.3);
        assert!(
            open.abs() > shadow.abs() + 1.0e-4,
            "the leeward swash shrinks with its exposure: {open} vs {shadow}"
        );
    }

    #[test]
    fn the_field_rebakes_only_past_a_hysteresis_step() {
        let field = bake_coastal_field(&HalfSpace, 0.0, Vec2::X, spec());
        assert!(
            !coastal_rebake_needed(&field, COAST_REBAKE_TIDE_STEP * 0.5, Vec2::X),
            "a tide inside the hysteresis band must not trigger a rebake"
        );
        assert!(coastal_rebake_needed(&field, COAST_REBAKE_TIDE_STEP * 2.0, Vec2::X));
        assert!(coastal_rebake_needed(&field, 0.0, -Vec2::X));
    }
}
