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

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ChannelObstacle {
    Boulder { center: Vec2, radius: f32 },
    Sandbar { center: Vec2, radius: f32, crest: f32 },
}

impl ChannelObstacle {
    pub fn center(&self) -> Vec2 {
        match self {
            ChannelObstacle::Boulder { center, .. } => *center,
            ChannelObstacle::Sandbar { center, .. } => *center,
        }
    }

    pub fn radius(&self) -> f32 {
        match self {
            ChannelObstacle::Boulder { radius, .. } => *radius,
            ChannelObstacle::Sandbar { radius, .. } => *radius,
        }
    }

    fn covers(&self, world: Vec2) -> bool {
        world.distance(self.center()) <= self.radius()
    }

    fn flow_at(&self, base: Vec2, world: Vec2) -> Vec2 {
        let speed = base.length();
        if speed <= 1e-6 {
            return base;
        }
        let direction = base / speed;
        let offset = world - self.center();
        let radius = self.radius();
        let reach = radius * 2.5;
        let distance = offset.length();
        if distance >= reach {
            return base;
        }
        let radial = offset / distance.max(1e-3);
        let around_axis = radial.perp();
        let side = if direction.dot(around_axis) >= 0.0 { 1.0 } else { -1.0 };
        let around = around_axis * side;
        let near = 1.0 - falloff(radius, reach, distance);
        let flank = direction.dot(around_axis).abs();
        let across = 1.0 - falloff(0.0, radius, offset.dot(direction.perp()).abs());
        let downstream = offset.dot(direction);
        let wake = if downstream > 0.0 { across * (1.0 - falloff(0.0, reach, downstream)) } else { 0.0 };
        let stagnation =
            if downstream < 0.0 { across * (1.0 - falloff(0.0, reach, -downstream)) } else { 0.0 };
        let dir = direction.lerp(around, near * flank).normalize_or_zero();
        let gain = (1.0
            + FLANK_GAIN * near * flank
            - WAKE_SLOWDOWN * wake
            - STAGNATION_SLOWDOWN * stagnation)
            .max(0.1);
        dir * speed * gain
    }
}

const DEFAULT_CHANNEL_DEPTH: f32 = 2.0;
const BANK_SLOWDOWN: f32 = 0.7;
const FLANK_GAIN: f32 = 0.6;
const WAKE_SLOWDOWN: f32 = 0.65;
const STAGNATION_SLOWDOWN: f32 = 0.5;

fn falloff(inner: f32, outer: f32, x: f32) -> f32 {
    let t = ((x - inner) / (outer - inner)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Debug)]
pub struct RiverSpline {
    pub body: WaterBodyId,
    pub spec: SplineSpec,
    pub width: SplineChannel<f32>,
    pub speed: SplineChannel<f32>,
    pub start_level: f32,
    pub end_level: f32,
    pub depth: f32,
    pub obstacles: Vec<ChannelObstacle>,
}

impl RiverSpline {
    pub fn new(
        body: WaterBodyId,
        spec: SplineSpec,
        width: SplineChannel<f32>,
        speed: SplineChannel<f32>,
        start_level: f32,
        end_level: f32,
    ) -> Self {
        Self {
            body,
            spec,
            width,
            speed,
            start_level,
            end_level,
            depth: DEFAULT_CHANNEL_DEPTH,
            obstacles: Vec::new(),
        }
    }

    pub fn with_obstacles(mut self, obstacles: impl IntoIterator<Item = ChannelObstacle>) -> Self {
        self.obstacles = obstacles.into_iter().collect();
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
            vec3(from.x, 0.0, from.y),
            vec3(to.x, 0.0, to.y),
        ]);
        Self::new(
            body,
            spec,
            SplineChannel::constant(width),
            SplineChannel::constant(speed),
            start_level,
            end_level,
        )
    }

    fn index(&self) -> Option<RiverIndex> {
        let sampled = SampledSpline::from_spec(&self.spec).ok()?;
        let spatial = SplineSpatialIndex::new(&sampled);
        Some(RiverIndex {
            body: self.body,
            spatial,
            width: self.width.clone(),
            speed: self.speed.clone(),
            start_level: self.start_level,
            end_level: self.end_level,
            depth: self.depth,
            obstacles: self.obstacles.clone(),
        })
    }
}

struct RiverIndex {
    body: WaterBodyId,
    spatial: SplineSpatialIndex,
    width: SplineChannel<f32>,
    speed: SplineChannel<f32>,
    start_level: f32,
    end_level: f32,
    depth: f32,
    obstacles: Vec<ChannelObstacle>,
}

impl RiverIndex {
    fn downhill(&self) -> f32 {
        if self.end_level > self.start_level {
            -1.0
        } else {
            1.0
        }
    }

    fn water_fullness(&self, world: Vec2) -> Option<f32> {
        let mut fullness: f32 = 1.0;
        for obstacle in &self.obstacles {
            if !obstacle.covers(world) {
                continue;
            }
            match *obstacle {
                ChannelObstacle::Boulder { .. } => return None,
                ChannelObstacle::Sandbar { crest, .. } => {
                    if crest >= self.depth {
                        return None;
                    }
                    fullness = fullness.min((self.depth - crest) / self.depth);
                }
            }
        }
        Some(fullness)
    }

    fn nearest(&self, world: Vec2) -> Option<(f32, f32, Vec2, f32)> {
        let hit = self.spatial.closest_point_xz(world);
        let width = self.width.sample(hit.u);
        if hit.distance_xz > width * 0.5 {
            return None;
        }
        let fullness = self.water_fullness(world)?;
        let level = self.start_level + (self.end_level - self.start_level) * hit.u;
        let along = self.speed.sample(hit.u) * self.downhill();
        let bank = 1.0 - BANK_SLOWDOWN * (hit.distance_xz / (width * 0.5)).powi(2);
        let base = hit.tangent.xz().normalize_or_zero() * along * bank;
        let flow = self
            .obstacles
            .iter()
            .fold(base, |flow, obstacle| obstacle.flow_at(flow, world))
            * (0.5 + 0.5 * fullness);
        Some((hit.distance_xz, level, flow, width))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LakeBasinShape {
    pub body: WaterBodyId,
    pub polygon: Vec<Vec2>,
    pub level: f32,
}

#[derive(Clone, Debug)]
pub struct BakedWaterField {
    pub spec: WaterBakeSpec,
    pub height: Vec<f32>,
    pub flow: Vec<Vec2>,
    pub distance: Vec<f32>,
    pub material_id: Vec<u16>,
}

impl BakedWaterField {
    pub fn index(&self, x: u32, y: u32) -> usize {
        y as usize * self.spec.resolution as usize + x as usize
    }

    pub fn wet_count(&self) -> usize {
        self.material_id.iter().filter(|id| **id != 0).count()
    }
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
    let mut wet = vec![false; count];
    let river_indices: Vec<RiverIndex> = rivers.iter().filter_map(|r| r.index()).collect();

    for y in 0..spec.resolution {
        for x in 0..spec.resolution {
            let world = spec.cell_center(x, y);
            let index = y as usize * spec.resolution as usize + x as usize;
            let mut best: Option<(f32, f32, Vec2, u16)> = None;
            for river in &river_indices {
                if let Some((distance, level, flow_value, _)) = river.nearest(world)
                    && best.as_ref().map(|(bd, ..)| distance < *bd).unwrap_or(true)
                {
                    best = Some((distance, level, flow_value, river.body.0));
                }
            }
            for lake in lakes {
                if point_in_polygon(world, &lake.polygon)
                    && best.as_ref().map(|(bd, ..)| *bd > 1.0e9).unwrap_or(true)
                {
                    best = Some((1.0e9 + 1.0, lake.level, Vec2::ZERO, lake.body.0));
                }
            }
            if let Some((_, level, flow_value, id)) = best {
                wet[index] = true;
                height[index] = level;
                flow[index] = flow_value;
                material_id[index] = id;
            }
        }
    }

    let distance = signed_distance(&wet, spec.resolution, spec.texel());
    BakedWaterField {
        spec,
        height,
        flow,
        distance,
        material_id,
    }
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

fn distance_transform(mask: &[bool], n: usize, texel: Vec2) -> Vec<f32> {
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
        assert!((field.flow[mid].x - 2.0).abs() < 0.2);
        assert!(field.flow[mid].y.abs() < 0.05);
        let far = field.index(25, 5);
        assert_eq!(field.material_id[far], 0);
        assert!(field.distance[far] < 0.0);
        assert!(field.distance[mid] > 0.0);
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

    #[test]
    fn a_narrow_channel_runs_faster_than_its_wide_approaches() {
        let river = RiverSpline::new(
            WaterBodyId(3),
            SplineSpec::new([vec3(0.0, 0.0, 50.0), vec3(100.0, 0.0, 50.0)]),
            SplineChannel::new([(0.0, 26.0), (0.5, 6.0), (1.0, 26.0)]),
            SplineChannel::new([(0.0, 0.5), (0.5, 2.2), (1.0, 0.5)]),
            10.0,
            0.0,
        );
        let field = bake_water_field(spec(), &[river], &[]);
        let wide = field.flow[field.index(5, 25)].length();
        let neck = field.flow[field.index(25, 25)].length();
        assert!(
            neck > wide * 1.2,
            "the authored speed channel must hurry the neck: {neck} vs {wide}"
        );
    }

    #[test]
    fn the_current_slows_towards_the_banks() {
        let field = bake_water_field(spec(), &[straight_river()], &[]);
        let thalweg = field.flow[field.index(25, 25)].length();
        let bank = field.flow[field.index(25, 27)].length();
        assert!(
            bank < thalweg * 0.5,
            "bank friction must lag the thalweg: {bank} vs {thalweg}"
        );
    }

    #[test]
    fn a_sandbar_cresting_above_the_depth_is_a_dry_island() {
        let river = straight_river().with_obstacles([ChannelObstacle::Sandbar {
            center: Vec2::new(50.0, 50.0),
            radius: 2.0,
            crest: 2.0,
        }]);
        let field = bake_water_field(spec(), &[river], &[]);
        assert_eq!(field.material_id[field.index(25, 25)], DRY_ID);
        assert_eq!(field.material_id[field.index(25, 23)], 3);
    }

    #[test]
    fn the_current_hurries_around_a_bar() {
        let bar = ChannelObstacle::Sandbar {
            center: Vec2::new(50.0, 50.0),
            radius: 2.0,
            crest: 1.0,
        };
        let plain = bake_water_field(spec(), &[straight_river()], &[]);
        let barred = bake_water_field(spec(), &[straight_river().with_obstacles([bar])], &[]);
        let beside = |field: &BakedWaterField| field.flow[field.index(25, 26)];
        let quartering = |field: &BakedWaterField| field.flow[field.index(24, 26)];
        let (flank, open) = (beside(&barred), beside(&plain));
        assert!(
            flank.length() > open.length() * 1.1,
            "the channel beside a bar must squeeze the current: {flank:?} vs {open:?}"
        );
        let (bent, straight) = (quartering(&barred), quartering(&plain));
        assert!(
            bent.y > straight.y + 0.3,
            "the current must bend around the bar: {bent:?} vs {straight:?}"
        );
    }
}
