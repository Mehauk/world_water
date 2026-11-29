use bevy::prelude::*;

use crate::{SeaBed, SeaState, mix};

pub const FLOOD_DRY_DEPTH: f32 = 0.02;

const MAX_SHARE: f32 = 0.2;
const MAX_STEP: f32 = 0.1;
const PROBE_SLACK: f32 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloodParams {
    pub fill_rate: f32,
    pub flow_rate: f32,
    pub evaporation: f32,
    pub depth_scale: f32,
}

impl Default for FloodParams {
    fn default() -> Self {
        Self {
            fill_rate: 0.6,
            flow_rate: 3.0,
            evaporation: 0.006,
            depth_scale: 0.2,
        }
    }
}

#[derive(Resource)]
pub struct FloodField {
    pub resolution: UVec2,
    pub bounds_min: Vec2,
    pub inv_size: Vec2,
    pub params: FloodParams,
    cell: Vec2,
    depths: Vec<f32>,
    delta: Vec<f32>,
    ground: Vec<f32>,
    ocean: Vec<bool>,
    probed: f32,
}

impl Default for FloodField {
    fn default() -> Self {
        Self {
            resolution: UVec2::ZERO,
            bounds_min: Vec2::ZERO,
            inv_size: Vec2::ZERO,
            params: FloodParams::default(),
            cell: Vec2::ONE,
            depths: Vec::new(),
            delta: Vec::new(),
            ground: Vec::new(),
            ocean: Vec::new(),
            probed: f32::NEG_INFINITY,
        }
    }
}

fn approach(value: f32, target: f32, limit: f32) -> f32 {
    let delta = target - value;
    if delta.abs() <= limit {
        return target;
    }
    value + delta.signum() * limit
}

impl FloodField {
    pub fn new(resolution: UVec2, bounds_min: Vec2, size: Vec2) -> Self {
        let resolution = resolution.max(UVec2::splat(1));
        let count = resolution.x as usize * resolution.y as usize;
        let cell = size / resolution.as_vec2();
        Self {
            resolution,
            bounds_min,
            inv_size: Vec2::splat(1.0) / size,
            params: FloodParams::default(),
            cell,
            depths: vec![0.0; count],
            delta: vec![0.0; count],
            ground: vec![0.0; count],
            ocean: vec![false; count],
            probed: f32::NEG_INFINITY,
        }
    }

    pub fn depths(&self) -> &[f32] {
        &self.depths
    }

    pub fn is_simulated(&self) -> bool {
        !self.depths.is_empty()
    }

    pub fn reset(&mut self, bed: &dyn SeaBed, sea_level: f32) {
        self.probe(bed, sea_level);
        for index in 0..self.depths.len() {
            self.depths[index] = if self.ocean[index] {
                (sea_level - self.ground[index]).max(0.0)
            } else {
                0.0
            };
        }
    }

    pub fn step(&mut self, bed: &dyn SeaBed, sea_level: f32, dt: f32) {
        if self.depths.is_empty() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(MAX_STEP);
        let count = self.depths.len();
        if (sea_level - self.probed).abs() > PROBE_SLACK {
            self.probe(bed, sea_level);
        }

        let rise = self.params.fill_rate * dt;
        for index in 0..count {
            if !self.ocean[index] {
                continue;
            }
            let target = (sea_level - self.ground[index]).max(0.0);
            self.depths[index] = approach(self.depths[index], target, rise);
        }

        self.delta.iter_mut().for_each(|value| *value = 0.0);
        let width = self.resolution.x as usize;
        let height = self.resolution.y as usize;
        for iz in 0..height {
            for ix in 0..width {
                let here = iz * width + ix;
                if ix + 1 < width {
                    self.flow(here, here + 1, dt);
                }
                if iz + 1 < height {
                    self.flow(here, here + width, dt);
                }
            }
        }

        let evaporation = self.params.evaporation;
        let scale = self.params.depth_scale;
        for index in 0..count {
            if self.ocean[index] {
                continue;
            }
            let mut depth = (self.depths[index] + self.delta[index]).max(0.0);
            if depth > 0.0 {
                depth -= evaporation * dt * depth / (depth + scale);
                if depth < FLOOD_DRY_DEPTH && self.delta[index] <= 0.0 {
                    depth = 0.0;
                }
            }
            self.depths[index] = depth;
        }
    }

    pub fn depth_at(&self, x: f32, z: f32) -> f32 {
        if self.depths.is_empty() {
            return 0.0;
        }
        let last = self.resolution.as_vec2() - Vec2::splat(1.0);
        let origin = ((Vec2::new(x, z) - self.bounds_min) / self.cell - Vec2::splat(0.5))
            .clamp(Vec2::ZERO, last);
        let width = self.resolution.x as usize;
        let ix = origin.x as usize;
        let iz = origin.y as usize;
        let ix1 = (ix + 1).min(last.x as usize);
        let iz1 = (iz + 1).min(last.y as usize);
        let at = |cx: usize, cz: usize| self.depths[cz * width + cx];
        let fx = origin.x - ix as f32;
        let fz = origin.y - iz as f32;
        mix(
            mix(at(ix, iz), at(ix1, iz), fx),
            mix(at(ix, iz1), at(ix1, iz1), fx),
            fz,
        )
    }

    pub fn surface_at(
        &self,
        sea: &SeaState,
        bed: &dyn SeaBed,
        x: f32,
        z: f32,
        time: f32,
    ) -> Option<f32> {
        if !self.is_simulated() {
            return sea.flooded_surface_height_at(bed, x, z, time);
        }
        let depth = self.depth_at(x, z);
        if depth <= FLOOD_DRY_DEPTH {
            return None;
        }
        Some(bed.ground_height(x, z) + depth + sea.swell_displacement_at(bed, x, z, time))
    }

    fn probe(&mut self, bed: &dyn SeaBed, sea_level: f32) {
        self.probed = sea_level;
        let width = self.resolution.x as usize;
        for iz in 0..self.resolution.y {
            for ix in 0..self.resolution.x {
                let x = self.bounds_min.x + (ix as f32 + 0.5) * self.cell.x;
                let z = self.bounds_min.y + (iz as f32 + 0.5) * self.cell.y;
                let index = iz as usize * width + ix as usize;
                self.ground[index] = bed.ground_height(x, z);
                self.ocean[index] = bed.spill_height(x, z) <= sea_level;
            }
        }
    }

    fn flow(&mut self, from: usize, to: usize, dt: f32) {
        let surface_from = self.ground[from] + self.depths[from];
        let surface_to = self.ground[to] + self.depths[to];
        let mut flux = (surface_from - surface_to) * self.params.flow_rate * dt;
        if flux > 0.0 {
            if !self.ocean[from] {
                flux = flux.min(self.depths[from] * MAX_SHARE);
            }
        } else if flux < 0.0 {
            if !self.ocean[to] {
                flux = flux.max(-(self.depths[to] * MAX_SHARE));
            }
        } else {
            return;
        }
        if flux == 0.0 {
            return;
        }
        if !self.ocean[from] {
            self.delta[from] -= flux;
        }
        if !self.ocean[to] {
            self.delta[to] += flux;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Puddle {
        ground: f32,
        spill: f32,
    }

    impl SeaBed for Puddle {
        fn ground_height(&self, _x: f32, _z: f32) -> f32 {
            self.ground
        }

        fn spill_height(&self, _x: f32, _z: f32) -> f32 {
            self.spill
        }

        fn texel(&self) -> Vec2 {
            Vec2::ONE
        }
    }

    struct WalledSea {
        basin_spill: f32,
    }

    impl SeaBed for WalledSea {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            if x < -5.0 {
                -2.0
            } else if x < 0.0 {
                2.0
            } else {
                -3.0
            }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            if x < -5.0 {
                self.ground_height(x, z)
            } else if x < 0.0 {
                2.0
            } else {
                self.basin_spill
            }
        }

        fn texel(&self) -> Vec2 {
            Vec2::splat(0.5)
        }
    }

    fn puddle(depth: f32) -> (FloodField, Puddle) {
        let bed = Puddle {
            ground: 0.0,
            spill: 0.0,
        };
        let mut field = FloodField::new(UVec2::splat(1), Vec2::ZERO, Vec2::splat(1.0));
        field.reset(&bed, depth);
        (field, bed)
    }

    fn walled_sea(basin_spill: f32) -> (FloodField, WalledSea) {
        let bed = WalledSea { basin_spill };
        let mut field = FloodField::new(
            UVec2::new(80, 1),
            Vec2::new(-20.0, 0.0),
            Vec2::new(40.0, 1.0),
        );
        field.reset(&bed, 0.0);
        (field, bed)
    }

    fn run(field: &mut FloodField, bed: &dyn SeaBed, sea_level: f32, seconds: f32) {
        let steps = (seconds * 64.0) as usize;
        for _ in 0..steps {
            field.step(bed, sea_level, 1.0 / 64.0);
        }
    }

    #[test]
    fn a_basin_starts_dry_below_its_sill() {
        let (field, _) = walled_sea(2.0);
        assert!(field.depth_at(-15.0, 0.5) > 1.0, "the open sea is full");
        assert_eq!(field.depth_at(10.0, 0.5), 0.0, "the walled basin holds nothing");
    }

    #[test]
    fn a_rising_sea_fills_a_connected_basin_over_time() {
        let (mut field, bed) = walled_sea(2.0);
        run(&mut field, &bed, 2.5, 1.0);
        let filling = field.depth_at(18.0, 0.5);
        assert!(filling > 0.0, "water made it over the sill: {filling}");
        assert!(
            filling < 5.0,
            "the basin is still filling rather than snapping level: {filling}"
        );

        run(&mut field, &bed, 2.5, 600.0);
        assert!(
            field.depth_at(18.0, 0.5) > 5.0,
            "the basin ends up level with the sea"
        );
    }

    #[test]
    fn a_landlocked_basin_fills_from_the_sill_inward() {
        let (mut field, bed) = walled_sea(3.0);
        field.params.evaporation = 0.0;
        run(&mut field, &bed, 2.5, 1.0);
        let near = field.depth_at(1.0, 0.5);
        let far = field.depth_at(18.0, 0.5);
        assert!(near > 0.0, "water spilled into the basin: {near}");
        assert!(far < near, "the front is still crossing the basin: {near} {far}");

        run(&mut field, &bed, 2.5, 2000.0);
        assert!(
            field.depth_at(18.0, 0.5) > 5.0,
            "the basin ends up level with the sea: {}",
            field.depth_at(18.0, 0.5)
        );
    }

    #[test]
    fn a_landlocked_basin_settles_below_the_sea_while_it_evaporates() {
        let (mut field, bed) = walled_sea(3.0);
        run(&mut field, &bed, 2.5, 2000.0);
        let settled = field.depth_at(18.0, 0.5);
        assert!(settled > 3.0, "the basin holds real water: {settled}");

        run(&mut field, &bed, 2.5, 5000.0);
        let later = field.depth_at(18.0, 0.5);
        assert!(
            (later - settled).abs() < 0.1,
            "what spills over the sill balances what the basin loses: {settled} {later}"
        );
    }

    #[test]
    fn water_left_behind_stays_and_then_evaporates() {
        let (mut field, bed) = walled_sea(2.0);
        run(&mut field, &bed, 2.5, 600.0);
        let filled = field.depth_at(18.0, 0.5);

        run(&mut field, &bed, 0.0, 1.0);
        let stranded = field.depth_at(18.0, 0.5);
        assert!(
            stranded > filled * 0.9,
            "the tide dropping does not drain the basin"
        );

        run(&mut field, &bed, 0.0, 600.0);
        assert!(
            field.depth_at(18.0, 0.5) < stranded,
            "the stranded water slowly bakes off"
        );
    }

    #[test]
    fn the_open_sea_never_evaporates() {
        let bed = Puddle {
            ground: -5.0,
            spill: -5.0,
        };
        let mut field = FloodField::new(UVec2::splat(1), Vec2::ZERO, Vec2::splat(1.0));
        field.reset(&bed, 0.0);
        assert!((field.depth_at(0.5, 0.5) - 5.0).abs() < 1e-6);
        run(&mut field, &bed, 0.0, 600.0);
        assert!((field.depth_at(0.5, 0.5) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn a_shallow_film_bakes_off_while_deep_water_remains() {
        let (mut shallow, bed) = puddle(0.05);
        let (mut deep, _) = puddle(1.0);
        run(&mut shallow, &bed, -1.0, 60.0);
        run(&mut deep, &bed, -1.0, 60.0);
        assert_eq!(shallow.depth_at(0.5, 0.5), 0.0, "the film is gone");
        assert!(deep.depth_at(0.5, 0.5) > 0.5, "the pool outlasts it");
    }

    #[test]
    fn deeper_water_loses_a_smaller_share_each_second() {
        let (mut shallow, bed) = puddle(0.1);
        let (mut deep, _) = puddle(2.0);
        run(&mut shallow, &bed, -1.0, 10.0);
        run(&mut deep, &bed, -1.0, 10.0);
        let shallow_loss = 0.1 - shallow.depth_at(0.5, 0.5);
        let deep_loss = 2.0 - deep.depth_at(0.5, 0.5);
        assert!(
            shallow_loss / 0.1 > deep_loss / 2.0,
            "evaporation bites shallow water harder: {shallow_loss} {deep_loss}"
        );
    }

    #[test]
    fn an_unsimulated_field_falls_back_to_the_instant_query() {
        let field = FloodField::default();
        let sea = SeaState::default();
        let bed = Puddle {
            ground: -1.0,
            spill: -1.0,
        };
        assert!(!field.is_simulated());
        assert_eq!(
            field.surface_at(&sea, &bed, 0.0, 0.0, 0.0).is_some(),
            sea.flooded_surface_height_at(&bed, 0.0, 0.0, 0.0).is_some()
        );
    }

    #[test]
    fn a_dry_cell_has_no_surface_to_stand_in() {
        let (mut field, bed) = puddle(0.05);
        run(&mut field, &bed, -1.0, 60.0);
        let sea = SeaState {
            sea_level: -1.0,
            swells_enabled: false,
            fft_enabled: false,
            ..default()
        };
        assert!(field.surface_at(&sea, &bed, 0.5, 0.5, 0.0).is_none());
    }

    #[test]
    fn depth_is_sampled_between_cells() {
        let (field, _) = walled_sea(2.0);
        let left = field.depth_at(-15.0, 0.5);
        let right = field.depth_at(-14.0, 0.5);
        assert!((left - right).abs() < 1e-6, "a flat sea samples flat");
    }
}
