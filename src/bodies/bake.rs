use bevy::mesh::VertexAttributeValues;
use bevy::prelude::*;
use bevy_splines::{SampledSpline, SplineChannel, SplineSpatialIndex, SplineSpec};

use crate::bodies::{WaterBodyId, point_in_polygon};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterBakeSpec {
    pub bounds_min: Vec2,
    pub bounds_max: Vec2,
    pub resolution: u32,
}

impl WaterBakeSpec {
    pub fn new(bounds_min: Vec2, bounds_max: Vec2, resolution: u32) -> Self {
        Self {
            bounds_min,
            bounds_max,
            resolution: resolution.max(2),
        }
    }

    pub fn texel(&self) -> Vec2 {
        (self.bounds_max - self.bounds_min) / self.resolution as f32
    }

    pub fn cell_center(&self, x: u32, y: u32) -> Vec2 {
        self.bounds_min + (vec2(x as f32, y as f32) + Vec2::splat(0.5)) * self.texel()
    }
}

pub const BANK_EDDY: f32 = 0.15;
pub const BANK_PROFILE_EXP: f32 = 2.2;
pub const DEFAULT_SLOPE_SPEED_GAIN: f32 = 1.2;
pub const DEFAULT_MAX_SPEED: f32 = 6.0;

#[derive(Clone, Debug)]
pub struct RiverSpline {
    pub body: WaterBodyId,
    pub spec: SplineSpec,
    pub width: SplineChannel<f32>,
    pub speed: SplineChannel<f32>,
    pub slope_speed_gain: f32,
    pub max_speed: f32,
}

impl RiverSpline {
    pub fn new(
        body: WaterBodyId,
        spec: SplineSpec,
        width: SplineChannel<f32>,
        speed: SplineChannel<f32>,
    ) -> Self {
        Self {
            body,
            spec,
            width,
            speed,
            slope_speed_gain: DEFAULT_SLOPE_SPEED_GAIN,
            max_speed: DEFAULT_MAX_SPEED,
        }
    }

    pub fn with_slope_speed(mut self, gain: f32, max_speed: f32) -> Self {
        self.slope_speed_gain = gain;
        self.max_speed = max_speed;
        self
    }

    pub fn enforce_downward(mut self) -> Self {
        let mut running = f32::MAX;
        for point in &mut self.spec.points {
            point.y = point.y.min(running);
            running = point.y;
        }
        self
    }

    pub fn straight(
        body: WaterBodyId,
        from: Vec2,
        to: Vec2,
        width: f32,
        speed: f32,
        start_level: f32,
        end_level: f32,
    ) -> Self {
        let spec = SplineSpec::new([
            vec3(from.x, start_level, from.y),
            vec3(to.x, end_level, to.y),
        ]);
        Self::new(
            body,
            spec,
            SplineChannel::constant(width),
            SplineChannel::constant(speed),
        )
    }

    fn index(&self) -> Option<RiverIndex> {
        let sampled = SampledSpline::from_spec(&self.spec).ok()?;
        Some(RiverIndex {
            body: self.body,
            spatial: SplineSpatialIndex::new(&sampled),
            width: self.width.clone(),
            speed: self.speed.clone(),
            slope_speed_gain: self.slope_speed_gain,
            max_speed: self.max_speed,
        })
    }
}

struct RiverIndex {
    body: WaterBodyId,
    spatial: SplineSpatialIndex,
    width: SplineChannel<f32>,
    speed: SplineChannel<f32>,
    slope_speed_gain: f32,
    max_speed: f32,
}

#[derive(Clone, Copy, Debug)]
struct RiverSample {
    distance_xz: f32,
    level: f32,
    flow: Vec2,
    width: f32,
    grade: f32,
    steepness: f32,
    center_weight: f32,
}

impl RiverIndex {
    fn nearest(&self, world: Vec2) -> RiverSample {
        let hit = self.spatial.closest_point_xz(world);
        let width = self.width.sample(hit.u);
        let base = self.speed.sample(hit.u);
        let horiz = hit.tangent.xz().length().max(1.0e-4);
        let grade = (-hit.tangent.y / horiz).max(0.0);
        let steepness = (-hit.tangent.y).max(0.0);
        let local_speed = (base * (1.0 + self.slope_speed_gain * grade.sqrt())).min(self.max_speed);
        let edge_t = (hit.distance_xz / (width * 0.5)).clamp(0.0, 1.0);
        let center_weight = (1.0 - edge_t.powf(BANK_PROFILE_EXP)).max(0.0);
        let flow_scale = BANK_EDDY + (1.0 - BANK_EDDY) * center_weight;
        RiverSample {
            distance_xz: hit.distance_xz,
            level: hit.closest_point.y,
            flow: hit.tangent.xz() * local_speed * flow_scale,
            width,
            grade,
            steepness,
            center_weight,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LakeBasinShape {
    pub body: WaterBodyId,
    pub polygon: Vec<Vec2>,
    pub level: f32,
}

#[derive(Resource, Clone, Debug)]
pub struct BakedWaterField {
    pub spec: WaterBakeSpec,
    pub height: Vec<f32>,
    pub flow: Vec<Vec2>,
    pub distance: Vec<f32>,
    pub material_id: Vec<u16>,
    pub center_weight: Vec<f32>,
    pub slope: Vec<f32>,
    pub steepness: Vec<f32>,
    pub plunge: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaterFieldSample {
    pub height: f32,
    pub flow: Vec2,
    pub center_weight: f32,
    pub slope: f32,
    pub steepness: f32,
    pub plunge: f32,
    pub wet: bool,
}

impl BakedWaterField {
    pub fn index(&self, x: u32, y: u32) -> usize {
        y as usize * self.spec.resolution as usize + x as usize
    }

    pub fn wet_count(&self) -> usize {
        self.material_id.iter().filter(|id| **id != 0).count()
    }

    pub fn body_field_rgba(&self) -> Vec<[f32; 4]> {
        (0..self.height.len())
            .map(|i| [self.flow[i].x, self.flow[i].y, self.center_weight[i], self.slope[i]])
            .collect()
    }

    pub fn sample_at(&self, world: Vec2) -> WaterFieldSample {
        let texel = self.spec.texel();
        let pos = (world - self.spec.bounds_min) / texel - Vec2::splat(0.5);
        let last = self.spec.resolution as f32 - 1.0;
        let clamped = pos.clamp(Vec2::ZERO, Vec2::splat(last));
        let x0 = clamped.x.floor() as u32;
        let y0 = clamped.y.floor() as u32;
        let x1 = (x0 + 1).min(self.spec.resolution - 1);
        let y1 = (y0 + 1).min(self.spec.resolution - 1);
        let f = clamped - vec2(x0 as f32, y0 as f32);
        let mix2 = |values: &[f32]| {
            let a = values[self.index(x0, y0)];
            let b = values[self.index(x1, y0)];
            let c = values[self.index(x0, y1)];
            let d = values[self.index(x1, y1)];
            (a * (1.0 - f.x) + b * f.x) * (1.0 - f.y) + (c * (1.0 - f.x) + d * f.x) * f.y
        };
        let mix2v = |values: &[Vec2]| {
            let a = values[self.index(x0, y0)];
            let b = values[self.index(x1, y0)];
            let c = values[self.index(x0, y1)];
            let d = values[self.index(x1, y1)];
            (a * (1.0 - f.x) + b * f.x) * (1.0 - f.y) + (c * (1.0 - f.x) + d * f.x) * f.y
        };
        let wet = |x: u32, y: u32| self.material_id[self.index(x, y)] != DRY_ID;
        WaterFieldSample {
            height: mix2(&self.height),
            flow: mix2v(&self.flow),
            center_weight: mix2(&self.center_weight),
            slope: mix2(&self.slope),
            steepness: mix2(&self.steepness),
            plunge: mix2(&self.plunge),
            wet: wet(x0, y0) || wet(x1, y1),
        }
    }
}

pub fn tag_river_corridor(mesh: &mut Mesh, field: &BakedWaterField) {
    let positions: Vec<[f32; 3]> = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(values)) => values.clone(),
        _ => return,
    };
    let uvs: Vec<[f32; 2]> = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
        Some(VertexAttributeValues::Float32x2(values)) => values.clone(),
        _ => Vec::new(),
    };
    let colors: Vec<[f32; 4]> = positions
        .iter()
        .map(|p| {
            let sample = field.sample_at(vec2(p[0], p[2]));
            [
                sample.center_weight,
                sample.slope,
                sample.steepness,
                sample.plunge,
            ]
        })
        .collect();
    if !uvs.is_empty() {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, uvs);
    }
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
}

const DRY_ID: u16 = 0;

pub fn bake_water_field(
    spec: WaterBakeSpec,
    rivers: &[RiverSpline],
    lakes: &[LakeBasinShape],
) -> BakedWaterField {
    let count = (spec.resolution as usize) * (spec.resolution as usize);
    let mut height = vec![0.0f32; count];
    let mut flow = vec![Vec2::ZERO; count];
    let mut material_id = vec![DRY_ID; count];
    let mut center_weight = vec![0.0f32; count];
    let mut slope = vec![0.0f32; count];
    let mut steepness = vec![0.0f32; count];
    let mut wet = vec![false; count];
    let river_indices: Vec<RiverIndex> = rivers.iter().filter_map(|r| r.index()).collect();

    for y in 0..spec.resolution {
        for x in 0..spec.resolution {
            let world = spec.cell_center(x, y);
            let index = y as usize * spec.resolution as usize + x as usize;
            let mut best: Option<(f32, RiverSample, u16)> = None;
            for river in &river_indices {
                let sample = river.nearest(world);
                if sample.distance_xz <= sample.width * 0.5
                    && best.as_ref().map(|(bd, ..)| sample.distance_xz < *bd).unwrap_or(true)
                {
                    best = Some((sample.distance_xz, sample, river.body.0));
                }
            }
            if let Some((_, sample, id)) = best {
                wet[index] = true;
                height[index] = sample.level;
                flow[index] = sample.flow;
                material_id[index] = id;
                center_weight[index] = sample.center_weight;
                slope[index] = sample.grade;
                steepness[index] = sample.steepness;
                continue;
            }
            for lake in lakes {
                if point_in_polygon(world, &lake.polygon) {
                    wet[index] = true;
                    height[index] = lake.level;
                    material_id[index] = lake.body.0;
                    center_weight[index] = 1.0;
                    break;
                }
            }
        }
    }

    let distance = signed_distance(&wet, spec.resolution, spec.texel());
    let plunge = plunge_foot(&spec, &material_id, &flow, &slope, &steepness);
    BakedWaterField {
        spec,
        height,
        flow,
        distance,
        material_id,
        center_weight,
        slope,
        steepness,
        plunge,
    }
}

fn plunge_foot(
    spec: &WaterBakeSpec,
    material_id: &[u16],
    flow: &[Vec2],
    slope: &[f32],
    steepness: &[f32],
) -> Vec<f32> {
    let n = spec.resolution as usize;
    let step = spec.texel().x.max(spec.texel().y);
    let mut plunge = vec![0.0f32; n * n];
    let cell_at = |world: Vec2| -> usize {
        let pos = ((world - spec.bounds_min) / spec.texel())
            .clamp(Vec2::ZERO, Vec2::splat(spec.resolution as f32 - 1.0));
        pos.y as usize * n + pos.x as usize
    };
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            if material_id[i] == DRY_ID || flow[i].length_squared() < 1.0e-6 {
                continue;
            }
            let world = spec.cell_center(x as u32, y as u32);
            let upstream = cell_at(world - flow[i].normalize() * step * 2.0);
            let t = (slope[i] / 0.25).clamp(0.0, 1.0);
            let flatness = 1.0 - t * t * (3.0 - 2.0 * t);
            plunge[i] = (steepness[upstream] - slope[i]).max(0.0) * flatness;
        }
    }
    plunge
}

fn signed_distance(wet: &[bool], resolution: u32, texel: Vec2) -> Vec<f32> {
    let n = resolution as usize;
    let inside_wet = distance_transform(wet, n, texel);
    let dry: Vec<bool> = wet.iter().map(|w| !*w).collect();
    let inside_dry = distance_transform(&dry, n, texel);
    (0..n * n)
        .map(|i| {
            if wet[i] {
                inside_dry[i]
            } else {
                -inside_wet[i]
            }
        })
        .collect()
}

pub(crate) fn distance_transform(mask: &[bool], n: usize, texel: Vec2) -> Vec<f32> {
    let diagonal = texel.x.hypot(texel.y);
    let mut dist = vec![f32::MAX / 4.0; n * n];
    for i in 0..n * n {
        if mask[i] {
            dist[i] = 0.0;
        }
    }
    for y in 0..n {
        for x in 0..n {
            let i = y * n + x;
            let mut best = dist[i];
            if x > 0 {
                best = best.min(dist[i - 1] + texel.x);
            }
            if y > 0 {
                best = best.min(dist[i - n] + texel.y);
            }
            if x > 0 && y > 0 {
                best = best.min(dist[i - n - 1] + diagonal);
            }
            if x + 1 < n && y > 0 {
                best = best.min(dist[i - n + 1] + diagonal);
            }
            dist[i] = best;
        }
    }
    for y in (0..n).rev() {
        for x in (0..n).rev() {
            let i = y * n + x;
            let mut best = dist[i];
            if x + 1 < n {
                best = best.min(dist[i + 1] + texel.x);
            }
            if y + 1 < n {
                best = best.min(dist[i + n] + texel.y);
            }
            if x + 1 < n && y + 1 < n {
                best = best.min(dist[i + n + 1] + diagonal);
            }
            if x > 0 && y + 1 < n {
                best = best.min(dist[i + n - 1] + diagonal);
            }
            dist[i] = best;
        }
    }
    dist
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight_river() -> RiverSpline {
        RiverSpline::straight(WaterBodyId(3), Vec2::new(0.0, 50.0), Vec2::new(100.0, 50.0), 8.0, 2.0, 10.0, 0.0)
    }

    fn square_lake() -> LakeBasinShape {
        LakeBasinShape {
            body: WaterBodyId(7),
            polygon: vec![
                Vec2::new(20.0, 20.0),
                Vec2::new(80.0, 20.0),
                Vec2::new(80.0, 80.0),
                Vec2::new(20.0, 80.0),
            ],
            level: 5.0,
        }
    }

    fn spec() -> WaterBakeSpec {
        WaterBakeSpec::new(Vec2::ZERO, Vec2::splat(100.0), 51)
    }

    #[test]
    fn river_bakes_a_band_with_flow_and_level_slope() {
        let field = bake_water_field(spec(), &[straight_river()], &[]);
        let mid = field.index(25, 25);
        assert_eq!(field.material_id[mid], 3);
        assert!((field.height[mid] - 5.0).abs() < 1.0);
        assert!(
            field.flow[mid].x > 2.0 && field.flow[mid].x < DEFAULT_MAX_SPEED,
            "a 10 m drop over 100 m must accelerate the flow past its base speed"
        );
        assert!(field.flow[mid].y.abs() < 0.05);
        let far = field.index(25, 5);
        assert_eq!(field.material_id[far], 0);
        assert!(field.distance[far] < 0.0);
        assert!(field.distance[mid] > 0.0);
    }

    #[test]
    fn the_center_channel_rushes_faster_than_the_banks() {
        let field = bake_water_field(spec(), &[straight_river()], &[]);
        let center = field.index(25, 25);
        let bank = field.index(25, 27);
        assert_eq!(field.material_id[bank], 3);
        assert!(field.center_weight[center] > field.center_weight[bank]);
        assert!(
            field.flow[center].length() > field.flow[bank].length() * 1.5,
            "the eddying bank must trail the rushing centre"
        );
    }

    #[test]
    fn a_steep_drop_bakes_grade_and_steepness() {
        let drop = RiverSpline::straight(
            WaterBodyId(3),
            Vec2::new(46.0, 50.0),
            Vec2::new(54.0, 50.0),
            8.0,
            2.0,
            8.0,
            0.0,
        );
        let field = bake_water_field(spec(), &[drop], &[]);
        let mid = field.index(25, 25);
        assert!(field.slope[mid] > 0.8, "an 8 m fall over 8 m is a ~45 degree cascade");
        assert!(field.steepness[mid] > 0.6);
    }

    #[test]
    fn enforce_downward_never_lets_the_channel_rise() {
        let spec = SplineSpec::new([
            vec3(0.0, 10.0, 0.0),
            vec3(10.0, 4.0, 0.0),
            vec3(20.0, 7.0, 0.0),
            vec3(30.0, 1.0, 0.0),
        ]);
        let river = RiverSpline::new(
            WaterBodyId(3),
            spec,
            SplineChannel::constant(8.0),
            SplineChannel::constant(2.0),
        )
        .enforce_downward();
        let ys: Vec<f32> = river.spec.points.iter().map(|p| p.y).collect();
        assert_eq!(ys, vec![10.0, 4.0, 4.0, 1.0]);
    }

    #[test]
    fn the_body_field_rgba_packs_flow_and_profile() {
        let field = bake_water_field(spec(), &[straight_river()], &[]);
        let mid = field.index(25, 25);
        let texel = field.body_field_rgba()[mid];
        assert!((texel[0] - field.flow[mid].x).abs() < 1.0e-6);
        assert!((texel[1] - field.flow[mid].y).abs() < 1.0e-6);
        assert!(texel[2] > 0.9, "the centre cell carries full centre weight");
        assert!(texel[3] > 0.0, "the sloped reach carries its grade");
    }

    #[test]
    fn lake_bakes_a_filled_basin() {
        let field = bake_water_field(spec(), &[], &[square_lake()]);
        let centre = field.index(25, 25);
        assert_eq!(field.material_id[centre], 7);
        assert_eq!(field.height[centre], 5.0);
        assert_eq!(field.flow[centre], Vec2::ZERO);
        let corner = field.index(2, 2);
        assert_eq!(field.material_id[corner], 0);
        let expected_wet = 60.0 * 60.0;
        let texel_area = spec().texel().x * spec().texel().y;
        let wet_area = field.wet_count() as f32 * texel_area;
        assert!((wet_area - expected_wet).abs() / expected_wet < 0.05);
    }

    #[test]
    fn distance_field_peaks_at_the_lake_centre() {
        let field = bake_water_field(spec(), &[], &[square_lake()]);
        let centre = field.index(25, 25);
        let edge = field.index(25, 15);
        assert!(field.distance[centre] > field.distance[edge]);
        assert!((field.distance[centre] - 30.0).abs() < 3.0);
    }

    #[test]
    fn river_beats_lake_where_they_overlap() {
        let field = bake_water_field(spec(), &[straight_river()], &[square_lake()]);
        let crossing = field.index(25, 25);
        assert_eq!(field.material_id[crossing], 3);
    }

    #[test]
    fn dry_bake_is_all_dry() {
        let field = bake_water_field(spec(), &[], &[]);
        assert_eq!(field.wet_count(), 0);
        assert!(field.distance.iter().all(|d| *d <= 0.0));
    }
}
