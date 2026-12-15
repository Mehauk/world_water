use bevy::prelude::*;
use bevy_splines::{SampledSpline, SplineChannel, SplineSpatialIndex, SplineSpec};

use crate::bodies::flow_edit::FlowEditLayer;
use crate::bodies::lbm_bake::{ChannelCell, ChannelShape, solve_channel};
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
}

#[derive(Clone, Debug)]
pub struct RiverFlowBake {
    pub texel: f32,
    pub steps: usize,
    pub depth: f32,
    pub edits: FlowEditLayer,
}

impl Default for RiverFlowBake {
    fn default() -> Self {
        Self {
            texel: 0.75,
            steps: 0,
            depth: 2.0,
            edits: FlowEditLayer::default(),
        }
    }
}

impl RiverFlowBake {
    pub fn solved(texel: f32, steps: usize, depth: f32) -> Self {
        Self {
            texel,
            steps,
            depth,
            edits: FlowEditLayer::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct RiverSpline {
    pub body: WaterBodyId,
    pub spec: SplineSpec,
    pub width: SplineChannel<f32>,
    pub speed: SplineChannel<f32>,
    pub start_level: f32,
    pub end_level: f32,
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
        let total = sampled.total_length();
        let start = sampled.position_at_distance(0.0).xz();
        let end = sampled.position_at_distance(total).xz();
        let start_tangent = sampled.tangent_at_distance(0.0).xz().normalize_or_zero();
        let end_tangent = sampled
            .tangent_at_distance(total)
            .xz()
            .normalize_or_zero();
        let spatial = SplineSpatialIndex::new(&sampled);
        Some(RiverIndex {
            body: self.body,
            route: sampled,
            spatial,
            width: self.width.clone(),
            speed: self.speed.clone(),
            start_level: self.start_level,
            end_level: self.end_level,
            obstacles: self.obstacles.clone(),
            start,
            end,
            start_tangent,
            end_tangent,
        })
    }
}

struct RiverIndex {
    body: WaterBodyId,
    route: SampledSpline,
    spatial: SplineSpatialIndex,
    width: SplineChannel<f32>,
    speed: SplineChannel<f32>,
    start_level: f32,
    end_level: f32,
    obstacles: Vec<ChannelObstacle>,
    start: Vec2,
    end: Vec2,
    start_tangent: Vec2,
    end_tangent: Vec2,
}

impl RiverIndex {
    fn downhill(&self) -> f32 {
        if self.end_level > self.start_level {
            -1.0
        } else {
            1.0
        }
    }

    fn half_width(&self, u: f32) -> f32 {
        self.width.sample(u) * 0.5
    }

    fn nearest(&self, world: Vec2) -> (f32, f32, Vec2, f32) {
        let hit = self.spatial.closest_point_xz(world);
        let width = self.width.sample(hit.u);
        let speed = self.speed.sample(hit.u) * self.downhill();
        let level = self.start_level + (self.end_level - self.start_level) * hit.u;
        (hit.distance_xz, level, hit.tangent.xz() * speed, width)
    }

    fn project(&self, world: Vec2) -> (f32, f32, Vec2) {
        let behind = (world - self.start).dot(self.start_tangent);
        if behind < 0.0 {
            return (
                0.0,
                (world - self.start - self.start_tangent * behind).length(),
                self.start_tangent,
            );
        }
        let past = (world - self.end).dot(self.end_tangent);
        if past > 0.0 {
            return (
                1.0,
                (world - self.end - self.end_tangent * past).length(),
                self.end_tangent,
            );
        }
        let hit = self.spatial.closest_point_xz(world);
        (hit.u, hit.distance_xz, hit.tangent.xz().normalize_or_zero())
    }

    fn island_at(&self, world: Vec2, depth: f32) -> bool {
        self.water_fullness(world, depth).is_none()
    }

    fn water_fullness(&self, world: Vec2, depth: f32) -> Option<f32> {
        let mut fullness: f32 = 1.0;
        for obstacle in &self.obstacles {
            if !obstacle.covers(world) {
                continue;
            }
            match *obstacle {
                ChannelObstacle::Boulder { .. } => return None,
                ChannelObstacle::Sandbar { crest, .. } => {
                    if crest >= depth {
                        return None;
                    }
                    fullness = fullness.min((depth - crest) / depth);
                }
            }
        }
        Some(fullness)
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
    flow_bake: &RiverFlowBake,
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
                let (distance, level, flow_value, width) = river.nearest(world);
                if distance <= width * 0.5
                    && !river.island_at(world, flow_bake.depth)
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

    if flow_bake.steps > 0 {
        for river in &river_indices {
            let Some((shape, design)) = channel_shape(river, flow_bake) else {
                continue;
            };
            let mut solved = solve_channel(&shape, flow_bake.steps);
            let mean = solved.mean_speed();
            if mean <= 1.0e-6 {
                continue;
            }
            solved.scale_by(design / mean);
            if flow_bake.edits.apply(&mut solved.grid).is_err() {
                continue;
            }
            for y in 0..spec.resolution {
                for x in 0..spec.resolution {
                    let index = y as usize * spec.resolution as usize + x as usize;
                    if material_id[index] != river.body.0 {
                        continue;
                    }
                    let Some(cell) = solved.grid.cell_at(spec.cell_center(x, y)) else {
                        continue;
                    };
                    if solved.fluid[cell] {
                        flow[index] = solved.grid.flow[cell];
                    }
                }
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

fn channel_shape(river: &RiverIndex, bake: &RiverFlowBake) -> Option<(ChannelShape, f32)> {
    let texel = bake.texel;
    if texel <= 0.0 {
        return None;
    }
    let reach = river.width.max_value() * 0.5 + texel;
    let mut min = Vec2::splat(f32::MAX);
    let mut max = Vec2::splat(f32::MIN);
    for point in river.route.polyline() {
        min = min.min(point.xz());
        max = max.max(point.xz());
    }
    min -= Vec2::splat(reach);
    max += Vec2::splat(reach);
    let width = ((max.x - min.x) / texel).ceil() as usize;
    let height = ((max.y - min.y) / texel).ceil() as usize;
    if width < 3 || height < 3 {
        return None;
    }
    let downhill = river.downhill();
    let mut cells = Vec::with_capacity(width * height);
    let mut design = 0.0;
    let mut water = 0usize;
    for y in 0..height {
        for x in 0..width {
            let world = min + (vec2(x as f32, y as f32) + Vec2::splat(0.5)) * texel;
            let (u, distance, tangent) = river.project(world);
            if distance > river.half_width(u) {
                cells.push(ChannelCell::Bank);
                continue;
            }
            design += river.speed.sample(u);
            water += 1;
            match river.water_fullness(world, bake.depth) {
                None => cells.push(ChannelCell::Boulder),
                Some(fullness) => cells.push(ChannelCell::Water {
                    fullness,
                    direction: tangent * downhill,
                }),
            }
        }
    }
    if water == 0 {
        return None;
    }
    Some((
        ChannelShape {
            origin: min,
            texel,
            width,
            height,
            travel: (river.end - river.start) * downhill,
            cells,
        },
        design / water as f32,
    ))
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
    use std::ops::Range;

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
        let field = bake_water_field(spec(), &[straight_river()], &[], &RiverFlowBake::default());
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
        let field = bake_water_field(spec(), &[], &[square_lake()], &RiverFlowBake::default());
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
        let field = bake_water_field(spec(), &[], &[square_lake()], &RiverFlowBake::default());
        let centre = field.index(25, 25);
        let edge = field.index(25, 15);
        assert!(field.distance[centre] > field.distance[edge]);
        assert!((field.distance[centre] - 30.0).abs() < 3.0);
    }

    #[test]
    fn river_beats_lake_where_they_overlap() {
        let field = bake_water_field(
            spec(),
            &[straight_river()],
            &[square_lake()],
            &RiverFlowBake::default(),
        );
        let crossing = field.index(25, 25);
        assert_eq!(field.material_id[crossing], 3);
    }

    #[test]
    fn dry_bake_is_all_dry() {
        let field = bake_water_field(spec(), &[], &[], &RiverFlowBake::default());
        assert_eq!(field.wet_count(), 0);
        assert!(field.distance.iter().all(|d| *d <= 0.0));
    }

    fn mean_speed_in(field: &BakedWaterField, x: Range<f32>, z: Range<f32>) -> f32 {
        let mut total = 0.0;
        let mut count = 0;
        for y in 0..field.spec.resolution {
            for x_cell in 0..field.spec.resolution {
                let at = field.spec.cell_center(x_cell, y);
                if !x.contains(&at.x) || !z.contains(&at.y) {
                    continue;
                }
                let index = field.index(x_cell, y);
                if field.material_id[index] == 0 {
                    continue;
                }
                total += field.flow[index].length();
                count += 1;
            }
        }
        if count == 0 {
            return 0.0;
        }
        total / count as f32
    }

    fn floodplain(obstacles: impl IntoIterator<Item = ChannelObstacle>) -> RiverSpline {
        RiverSpline::straight(
            WaterBodyId(3),
            Vec2::new(0.0, 50.0),
            Vec2::new(100.0, 50.0),
            18.0,
            2.0,
            10.0,
            0.0,
        )
        .with_obstacles(obstacles)
    }

    fn neck_river() -> RiverSpline {
        RiverSpline::new(
            WaterBodyId(3),
            SplineSpec::new([vec3(0.0, 0.0, 50.0), vec3(100.0, 0.0, 50.0)]),
            SplineChannel::new([(0.0, 26.0), (0.5, 6.0), (1.0, 26.0)]),
            SplineChannel::constant(2.0),
            10.0,
            0.0,
        )
    }

    fn solved() -> RiverFlowBake {
        RiverFlowBake::solved(0.8, 420, 2.0)
    }

    #[test]
    fn the_lbm_pins_the_channel_to_its_design_speed() {
        let field = bake_water_field(spec(), &[straight_river()], &[], &solved());
        let mean = mean_speed_in(&field, 20.0..80.0, 44.0..56.0);
        assert!(
            (mean - 2.0).abs() < 0.3,
            "the baked current must average its design speed: {mean}"
        );
    }

    #[test]
    fn the_lbm_speeds_the_current_through_a_narrow() {
        let field = bake_water_field(spec(), &[neck_river()], &[], &solved());
        let plain = bake_water_field(
            spec(),
            &[neck_river()],
            &[],
            &RiverFlowBake::default(),
        );
        let wide = mean_speed_in(&field, 6.0..16.0, 46.0..54.0);
        let neck = mean_speed_in(&field, 47.0..53.0, 47.0..53.0);
        assert!(
            neck > wide * 1.2,
            "the neck must pinch the flow faster: {neck} vs {wide}"
        );
        let flat_wide = mean_speed_in(&plain, 6.0..16.0, 46.0..54.0);
        let flat_neck = mean_speed_in(&plain, 47.0..53.0, 47.0..53.0);
        assert!(
            (flat_neck - flat_wide).abs() < 0.1,
            "the analytic bake cannot see the neck at all"
        );
    }

    #[test]
    fn a_boulder_stands_proud_and_wakes_the_current() {
        let boulder = ChannelObstacle::Boulder {
            center: Vec2::new(50.0, 50.0),
            radius: 3.0,
        };
        let field = bake_water_field(spec(), &[floodplain([boulder])], &[], &solved());
        let on_rock = field.index(25, 25);
        assert_eq!(
            field.material_id[on_rock], 0,
            "a boulder is rock, not water"
        );
        let free = mean_speed_in(&field, 54.0..58.0, 55.0..58.0);
        let lee = mean_speed_in(&field, 54.0..58.0, 49.0..51.0);
        assert!(
            lee < free * 0.7,
            "the lee of a boulder must slack: {lee} vs {free}"
        );
        let shoulder = mean_speed_in(&field, 49.0..51.0, 53.5..57.0);
        assert!(
            shoulder > free * 1.2,
            "the gap beside a boulder must hurry: {shoulder} vs {free}"
        );
    }

    #[test]
    fn a_sandbar_shallows_the_channel_and_hurries_the_water() {
        let bar = ChannelObstacle::Sandbar {
            center: Vec2::new(50.0, 50.0),
            radius: 4.0,
            crest: 1.4,
        };
        let field = bake_water_field(spec(), &[floodplain([bar])], &[], &solved());
        let plain = bake_water_field(spec(), &[floodplain([])], &[], &solved());
        let over = mean_speed_in(&field, 48.0..52.0, 48.0..52.0);
        let flat = mean_speed_in(&plain, 48.0..52.0, 48.0..52.0);
        assert!(
            over > flat * 1.1,
            "water squeezed over a bar must run faster: {over} vs {flat}"
        );
        let on_bar = field.index(25, 25);
        assert_ne!(
            field.material_id[on_bar], 0,
            "a bar under the surface stays wet"
        );
    }

    #[test]
    fn a_bar_tall_enough_to_break_surface_becomes_an_island() {
        let bar = ChannelObstacle::Sandbar {
            center: Vec2::new(50.0, 50.0),
            radius: 3.0,
            crest: 2.5,
        };
        let field = bake_water_field(spec(), &[floodplain([bar])], &[], &solved());
        let on_bar = field.index(25, 25);
        assert_eq!(field.material_id[on_bar], 0, "the bar broke the surface");
    }

    #[test]
    fn a_flow_edit_brush_overrides_the_baked_current() {
        let mut bake = solved();
        bake.edits
            .brush(Vec2::new(50.0, 50.0), 5.0, Vec2::new(0.0, 6.0));
        let field = bake_water_field(spec(), &[floodplain([])], &[], &bake);
        let jet = field.flow[field.index(25, 25)];
        assert!(
            (jet.y - 6.0).abs() < 0.4,
            "the brush must impose its own metres per second: {jet}"
        );
        assert!(jet.x.abs() < 1.0, "the jet must cut across the channel: {jet}");
    }
}
