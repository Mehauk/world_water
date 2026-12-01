use std::collections::VecDeque;

use bevy::prelude::*;

use crate::{SeaBed, SeaState, mix};

pub const FLOOD_DRY_DEPTH: f32 = 0.02;

const DRY_HYSTERESIS: f32 = 0.4;

const GRAVITY: f32 = 9.81;
const MAX_STEP: f32 = 0.1;
const PROBE_SLACK: f32 = 0.01;

const CREEP_FILM: f32 = 0.005;
const CREEP_RATE: f32 = 0.006;
const CREEP_GATE: f32 = 0.3;
const FRONT_EVA: f32 = 0.25;
const SOAK_RATE: f32 = 0.2;
const SOIL_DRY_RATE: f32 = 1.0 / 45.0;

const NEIGHBOURS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (-1, 1),
    (1, -1),
    (-1, -1),
];

const EAST: usize = 0;
const WEST: usize = 1;
const SOUTH: usize = 2;
const NORTH: usize = 3;
const SOUTH_EAST: usize = 4;
const SOUTH_WEST: usize = 5;
const NORTH_EAST: usize = 6;
const NORTH_WEST: usize = 7;
const PIPES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloodParams {
    pub fill_rate: f32,
    pub momentum: f32,
    pub evaporation: f32,
    pub depth_scale: f32,
}

impl Default for FloodParams {
    fn default() -> Self {
        Self {
            fill_rate: 0.6,
            momentum: 0.98,
            evaporation: 0.002,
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
    sea: Vec<bool>,
    wet: Vec<bool>,
    soil: Vec<f32>,
    flux: Vec<[f32; PIPES]>,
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
            sea: Vec::new(),
            wet: Vec::new(),
            soil: Vec::new(),
            flux: Vec::new(),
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

fn accelerate(held: f32, gamma: f32, kick: f32, head: f32) -> f32 {
    (gamma * held + kick * head).max(0.0)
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
            sea: vec![false; count],
            wet: vec![false; count],
            soil: vec![0.0; count],
            flux: vec![[0.0; PIPES]; count],
            probed: f32::NEG_INFINITY,
        }
    }

    pub fn depths(&self) -> &[f32] {
        &self.depths
    }

    pub fn wetness(&self) -> &[f32] {
        &self.soil
    }

    pub fn render_depths(&self) -> Vec<f32> {
        self.depths
            .iter()
            .zip(self.ocean.iter())
            .zip(self.wet.iter())
            .map(|((depth, ocean), wet)| {
                if *ocean {
                    *depth
                } else if *wet {
                    depth.max(FLOOD_DRY_DEPTH)
                } else {
                    0.0
                }
            })
            .collect()
    }

    pub fn is_simulated(&self) -> bool {
        !self.depths.is_empty()
    }

    pub fn reset(&mut self, bed: &dyn SeaBed, sea_level: f32) {
        self.probe(bed, sea_level);
        self.seed_ocean();
        for index in 0..self.depths.len() {
            self.depths[index] = if self.ocean[index] {
                (sea_level - self.ground[index]).max(0.0)
            } else {
                0.0
            };
            self.wet[index] = false;
            self.soil[index] = if self.ocean[index] { 1.0 } else { 0.0 };
            self.flux[index] = [0.0; PIPES];
        }
    }

    pub fn step(&mut self, bed: &dyn SeaBed, sea_level: f32, dt: f32) {
        if self.depths.is_empty() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(MAX_STEP);
        if (sea_level - self.probed).abs() > PROBE_SLACK {
            self.probe(bed, sea_level);
        }
        self.hold_to_tide(sea_level, dt);
        self.pour_pipes(dt);
        self.creep(dt);
        self.bake_off(dt);
    }

    pub fn rain(&mut self, rate: f32, dt: f32) {
        if self.depths.is_empty() || rate <= 0.0 || dt <= 0.0 {
            return;
        }
        let added = rate * dt;
        for index in 0..self.depths.len() {
            if !self.ocean[index] {
                self.depths[index] += added;
            }
        }
    }

    pub fn pour_at(&mut self, x: f32, z: f32, depth: f32) {
        if self.depths.is_empty() || depth <= 0.0 {
            return;
        }
        let last = self.resolution.as_vec2() - Vec2::splat(1.0);
        let at = ((Vec2::new(x, z) - self.bounds_min) / self.cell).clamp(Vec2::ZERO, last);
        let index = at.y as usize * self.resolution.x as usize + at.x as usize;
        if !self.ocean[index] {
            self.depths[index] += depth;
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
                self.ground[iz as usize * width + ix as usize] = bed.ground_height(x, z);
            }
        }
    }

    fn seed_ocean(&mut self) {
        self.sea.iter_mut().for_each(|cell| *cell = false);
        let width = self.resolution.x as usize;
        let height = self.resolution.y as usize;
        let mut frontier: VecDeque<usize> = VecDeque::new();
        for ix in 0..width {
            self.admit(ix, &mut frontier);
            self.admit((height - 1) * width + ix, &mut frontier);
        }
        for iz in 0..height {
            self.admit(iz * width, &mut frontier);
            self.admit(iz * width + width - 1, &mut frontier);
        }
        while let Some(here) = frontier.pop_front() {
            let ix = here % width;
            let iz = here / width;
            if ix + 1 < width {
                self.admit(here + 1, &mut frontier);
            }
            if ix > 0 {
                self.admit(here - 1, &mut frontier);
            }
            if iz + 1 < height {
                self.admit(here + width, &mut frontier);
            }
            if iz > 0 {
                self.admit(here - width, &mut frontier);
            }
        }
        self.ocean.copy_from_slice(&self.sea);
    }

    fn admit(&mut self, index: usize, frontier: &mut VecDeque<usize>) {
        if !self.sea[index] && self.ground[index] <= self.probed {
            self.sea[index] = true;
            frontier.push_back(index);
        }
    }

    fn hold_to_tide(&mut self, sea_level: f32, dt: f32) {
        let rise = self.params.fill_rate * dt;
        for index in 0..self.depths.len() {
            if !self.sea[index] {
                continue;
            }
            if self.ground[index] > sea_level {
                self.ocean[index] = false;
                self.wet[index] = false;
                continue;
            }
            self.ocean[index] = true;
            self.soil[index] = 1.0;
            self.depths[index] = approach(self.depths[index], sea_level - self.ground[index], rise);
        }
    }

    fn pour_pipes(&mut self, dt: f32) {
        let width = self.resolution.x as usize;
        let height = self.resolution.y as usize;
        let area = self.cell.x * self.cell.y;
        let gamma = self.params.momentum;
        let kick_x = dt * self.cell.y * GRAVITY;
        let kick_z = dt * self.cell.x * GRAVITY;
        let kick_corner = (kick_x + kick_z) * 0.25;
        self.delta.iter_mut().for_each(|value| *value = 0.0);
        for iz in 0..height {
            for ix in 0..width {
                let here = iz * width + ix;
                let surface = self.ground[here] + self.depths[here];
                let held = self.flux[here];
                let mut pipes = [0.0; PIPES];
                if ix + 1 < width {
                    pipes[EAST] = accelerate(held[EAST], gamma, kick_x, surface - self.surface(here + 1));
                }
                if ix > 0 {
                    pipes[WEST] = accelerate(held[WEST], gamma, kick_x, surface - self.surface(here - 1));
                }
                if iz + 1 < height {
                    pipes[SOUTH] = accelerate(held[SOUTH], gamma, kick_z, surface - self.surface(here + width));
                }
                if iz > 0 {
                    pipes[NORTH] = accelerate(held[NORTH], gamma, kick_z, surface - self.surface(here - width));
                }
                if ix + 1 < width && iz + 1 < height {
                    pipes[SOUTH_EAST] = accelerate(
                        held[SOUTH_EAST],
                        gamma,
                        kick_corner,
                        surface - self.surface(here + width + 1),
                    );
                }
                if ix > 0 && iz + 1 < height {
                    pipes[SOUTH_WEST] = accelerate(
                        held[SOUTH_WEST],
                        gamma,
                        kick_corner,
                        surface - self.surface(here + width - 1),
                    );
                }
                if ix + 1 < width && iz > 0 {
                    pipes[NORTH_EAST] = accelerate(
                        held[NORTH_EAST],
                        gamma,
                        kick_corner,
                        surface - self.surface(here - width + 1),
                    );
                }
                if ix > 0 && iz > 0 {
                    pipes[NORTH_WEST] = accelerate(
                        held[NORTH_WEST],
                        gamma,
                        kick_corner,
                        surface - self.surface(here - width - 1),
                    );
                }
                let mut out = pipes.iter().sum::<f32>() * dt;
                if !self.ocean[here] {
                    let pocket = self.depths[here] * area;
                    if out > pocket {
                        let share = pocket / out;
                        pipes.iter_mut().for_each(|flux| *flux *= share);
                        out = pocket;
                    }
                }
                self.flux[here] = pipes;
                self.delta[here] -= out / area;
                if ix + 1 < width {
                    self.delta[here + 1] += pipes[EAST] * dt / area;
                }
                if ix > 0 {
                    self.delta[here - 1] += pipes[WEST] * dt / area;
                }
                if iz + 1 < height {
                    self.delta[here + width] += pipes[SOUTH] * dt / area;
                }
                if iz > 0 {
                    self.delta[here - width] += pipes[NORTH] * dt / area;
                }
                if ix + 1 < width && iz + 1 < height {
                    self.delta[here + width + 1] += pipes[SOUTH_EAST] * dt / area;
                }
                if ix > 0 && iz + 1 < height {
                    self.delta[here + width - 1] += pipes[SOUTH_WEST] * dt / area;
                }
                if ix + 1 < width && iz > 0 {
                    self.delta[here - width + 1] += pipes[NORTH_EAST] * dt / area;
                }
                if ix > 0 && iz > 0 {
                    self.delta[here - width - 1] += pipes[NORTH_WEST] * dt / area;
                }
            }
        }
    }

    fn surface(&self, index: usize) -> f32 {
        self.ground[index] + self.depths[index]
    }

    fn creep(&mut self, dt: f32) {
        let width = self.resolution.x as usize;
        let height = self.resolution.y as usize;
        for iz in 0..height {
            for ix in 0..width {
                let here = iz * width + ix;
                if self.ocean[here] {
                    continue;
                }
                let depth = self.depths[here];
                if depth <= CREEP_FILM || (self.delta[here] <= 0.0 && depth <= FLOOD_DRY_DEPTH) {
                    continue;
                }
                let surface = self.surface(here);
                let mut moves: [(usize, f32); 8] = [(0, 0.0); 8];
                let mut count = 0;
                let mut out = 0.0;
                for (dir, (dx, dz)) in NEIGHBOURS.iter().enumerate() {
                    let nx = ix as i32 + dx;
                    let nz = iz as i32 + dz;
                    if nx < 0 || nz < 0 || nx >= width as i32 || nz >= height as i32 {
                        continue;
                    }
                    let there = nz as usize * width + nx as usize;
                    if self.ocean[there] || self.depths[there] >= FLOOD_DRY_DEPTH {
                        continue;
                    }
                    if self.surface(there) > surface {
                        continue;
                    }
                    let chance = jitter(ix, iz, dir);
                    if chance < CREEP_GATE {
                        continue;
                    }
                    let amount = CREEP_RATE * dt * (0.5 + chance);
                    moves[count] = (there, amount);
                    count += 1;
                    out += amount;
                }
                if out <= 0.0 {
                    continue;
                }
                if out > depth {
                    let share = depth / out;
                    for entry in &mut moves[..count] {
                        entry.1 *= share;
                    }
                    out = depth;
                }
                self.delta[here] -= out;
                for (there, amount) in moves[..count].iter() {
                    self.delta[*there] += amount;
                }
            }
        }
    }

    fn bake_off(&mut self, dt: f32) {
        let evaporation = self.params.evaporation;
        let scale = self.params.depth_scale;
        let exit = FLOOD_DRY_DEPTH * DRY_HYSTERESIS;
        for index in 0..self.depths.len() {
            if self.ocean[index] {
                continue;
            }
            let mut depth = (self.depths[index] + self.delta[index]).max(0.0);
            if depth > 0.0 {
                let mut loss = evaporation * dt / (1.0 + depth / scale);
                if self.delta[index] > 0.0 {
                    loss *= FRONT_EVA;
                }
                depth -= loss;
            }
            if self.wet[index] {
                if depth < exit {
                    self.wet[index] = false;
                    depth = 0.0;
                }
            } else if depth >= FLOOD_DRY_DEPTH {
                self.wet[index] = true;
            }
            self.soil[index] = if depth > 0.0 {
                (self.soil[index] + SOAK_RATE * dt).min(1.0)
            } else {
                (self.soil[index] - SOIL_DRY_RATE * dt).max(0.0)
            };
            self.depths[index] = depth;
        }
    }
}

fn jitter(ix: usize, iz: usize, dir: usize) -> f32 {
    let mut hash = (ix as u32)
        .wrapping_mul(0x9E37_79B1)
        ^ (iz as u32).wrapping_mul(0x85EB_CA77)
        ^ (dir as u32).wrapping_mul(0xC2B2_AE3D);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x2545_F491);
    hash ^= hash >> 13;
    (hash & 0xFFFF) as f32 / 65535.0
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
        fn ground_height(&self, x: f32, z: f32) -> f32 {
            if x < -5.0 {
                -2.0
            } else if x < 0.0 || x >= 15.0 || z.abs() >= 1.0 {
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

    struct Bowl;

    impl SeaBed for Bowl {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            if x.abs() >= 3.0 {
                0.0
            } else if x < 0.0 {
                -1.0
            } else {
                -0.5
            }
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::ONE
        }
    }

    struct Shore;

    impl SeaBed for Shore {
        fn ground_height(&self, x: f32, _z: f32) -> f32 {
            x
        }

        fn spill_height(&self, x: f32, z: f32) -> f32 {
            self.ground_height(x, z)
        }

        fn texel(&self) -> Vec2 {
            Vec2::ONE
        }
    }

    fn shore() -> (FloodField, Shore) {
        let mut field =
            FloodField::new(UVec2::new(21, 1), Vec2::new(-10.0, 0.0), Vec2::splat(21.0));
        field.reset(&Shore, 0.0);
        (field, Shore)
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
            UVec2::new(80, 5),
            Vec2::new(-20.0, -1.25),
            Vec2::new(40.0, 2.5),
        );
        field.reset(&bed, 0.0);
        (field, bed)
    }

    fn bowl() -> (FloodField, Bowl) {
        let bed = Bowl;
        let mut field = FloodField::new(UVec2::new(8, 1), Vec2::new(-4.0, 0.0), Vec2::splat(8.0));
        field.reset(&bed, -5.0);
        (field, bed)
    }

    fn run(field: &mut FloodField, bed: &dyn SeaBed, sea_level: f32, seconds: f32) {
        let steps = (seconds * 64.0) as usize;
        for _ in 0..steps {
            field.step(bed, sea_level, 1.0 / 64.0);
        }
    }

    #[test]
    fn a_poured_flood_front_spreads_round_not_square() {
        let bed = Puddle {
            ground: 1.0,
            spill: 1.0,
        };
        let mut field = FloodField::new(UVec2::splat(41), Vec2::splat(-20.5), Vec2::splat(41.0));
        field.reset(&bed, 0.0);
        field.params.evaporation = 0.0;
        field.pour_at(0.0, 0.0, 40.0);
        run(&mut field, &bed, 0.0, 1.0);

        let width = field.resolution.x as usize;
        let centre = 20;
        let at = |ix: usize, iz: usize| field.depths[iz * width + ix];
        let mut axis = 0;
        let mut corner = 0;
        for k in 0..15 {
            if at(centre + k, centre) > 0.001 {
                axis = k;
            }
            if at(centre + k, centre + k) > 0.001 {
                corner = k;
            }
        }
        assert!(axis > 0 && corner > 0, "the front travelled: {axis} {corner}");
        let along_axis = axis as f32;
        let along_corner = corner as f32 * std::f32::consts::SQRT_2;
        assert!(
            along_corner > along_axis * 0.85,
            "the front is round, not the diamond axis-only pipes draw: {along_axis} {along_corner}"
        );
    }

    #[test]
    fn a_poured_front_keeps_advancing_on_flat_ground() {
        let bed = Puddle {
            ground: 1.0,
            spill: 1.0,
        };
        let mut field = FloodField::new(UVec2::splat(81), Vec2::splat(-40.5), Vec2::splat(81.0));
        field.reset(&bed, 0.0);
        let wet_cells = |field: &FloodField| field.depths.iter().filter(|d| **d > 0.0).count();

        let mut early = 0;
        for step in 0..(20 * 64) {
            field.pour_at(0.0, 0.0, 0.02);
            field.step(&bed, 0.0, 1.0 / 64.0);
            if step == 5 * 64 {
                early = wet_cells(&field);
            }
        }
        let late = wet_cells(&field);
        assert!(
            late > early && late > 100,
            "a fed front keeps creeping outward: {early} -> {late}"
        );
    }

    #[test]
    fn soil_wets_under_standing_water_and_dries_after_it_recedes() {
        let (mut field, bed) = dry_land();
        field.params.evaporation = 0.0;
        field.depths[0] = 0.05;
        run(&mut field, &bed, 0.0, 10.0);
        assert!(
            field.wetness()[0] > 0.9,
            "standing water soaks the soil: {}",
            field.wetness()[0]
        );

        field.depths[0] = 0.0;
        field.step(&bed, 0.0, 1.0 / 64.0);
        assert!(
            field.wetness()[0] > 0.9,
            "the soil stays damp once the water is gone"
        );

        run(&mut field, &bed, 0.0, 60.0);
        assert!(
            field.wetness()[0] < 0.05,
            "and dries out again over about a minute: {}",
            field.wetness()[0]
        );
    }

    #[test]
    fn the_sea_keeps_its_sand_wet() {
        let (field, _) = walled_sea(2.0);
        let width = field.resolution.x as usize;
        let at = |x: f32, z: f32| {
            let ix = ((x + 20.0) / 0.5) as usize;
            let iz = ((z + 1.25) / 0.5) as usize;
            field.wetness()[iz * width + ix]
        };
        assert_eq!(at(-15.0, 0.5), 1.0, "the open sea starts saturated");
        assert_eq!(at(10.0, 0.5), 0.0, "the dry basin starts parched");
    }

    #[test]
    fn rain_wets_the_land_but_never_the_sea() {
        let (mut field, _) = walled_sea(2.0);
        let sea_before = field.depth_at(-15.0, 0.5);
        field.rain(0.01, 1.0);
        assert!(
            field.depth_at(10.0, 0.5) > 0.0,
            "rain pools on the dry basin"
        );
        assert_eq!(
            field.depth_at(-15.0, 0.5), sea_before,
            "the sea does not care about rain"
        );
    }


    #[test]
    fn a_shore_the_tide_drains_is_reweted_when_the_tide_returns() {
        let (mut field, bed) = shore();
        let shore_cell = 9;
        assert!(field.ocean[shore_cell], "the shore starts under the tide");

        run(&mut field, &bed, -6.0, 1.0);
        assert!(!field.ocean[shore_cell], "the low tide uncovers the shore");

        run(&mut field, &bed, 0.0, 1.0);
        assert!(
            field.ocean[shore_cell],
            "the returning tide re-admits the shore it uncovered"
        );
        assert!(
            field.depths[shore_cell] > 0.0,
            "and the shore holds water again"
        );
    }

    #[test]
    fn a_thin_film_evaporates_away_instead_of_being_discarded() {
        let (mut field, _) = dry_land();
        field.depths[0] = 0.015;
        field.delta[0] = 0.0;
        field.bake_off(1.0);
        let left = field.depths[0];
        assert!(
            left > 0.0,
            "a film under the wet depth evaporates rather than being wiped to nothing"
        );
        assert!(left < 0.015, "and it keeps losing water: {left}");
    }

    #[test]
    fn a_basin_starts_dry_below_its_sill() {
        let (field, _) = walled_sea(2.0);
        assert!(field.depth_at(-15.0, 0.5) > 1.0, "the open sea is full");
        assert_eq!(field.depth_at(10.0, 0.5), 0.0, "the walled basin holds nothing");
    }

    #[test]
    fn a_basin_below_its_sill_stays_dry_until_water_pours_in() {
        let (field, _) = walled_sea(0.0);
        assert_eq!(
            field.depth_at(10.0, 0.5),
            0.0,
            "a basin whose floor sits under sea level still starts empty"
        );
    }

    #[test]
    fn a_rising_sea_never_floods_a_walled_basin_from_below() {
        let (mut field, bed) = walled_sea(0.0);
        run(&mut field, &bed, 2.5, 1.0);
        let filling = field.depth_at(10.0, 0.5);
        assert!(
            filling < 1.0,
            "water only enters by pouring over the sill: {filling}"
        );
    }

    #[test]
    fn a_rising_sea_fills_a_connected_basin_over_time() {
        let (mut field, bed) = walled_sea(2.0);
        field.params.evaporation = 0.0;
        run(&mut field, &bed, 2.5, 30.0);
        let filling = field.depth_at(13.0, 0.5);
        assert!(filling > 0.0, "water made it over the sill: {filling}");
        assert!(
            filling < 5.0,
            "the basin is still filling rather than snapping level: {filling}"
        );

        run(&mut field, &bed, 2.5, 600.0);
        assert!(
            field.depth_at(13.0, 0.5) > 5.0,
            "the basin ends up level with the sea"
        );
    }

    #[test]
    fn a_landlocked_basin_fills_from_the_sill_inward() {
        let (mut field, bed) = walled_sea(3.0);
        field.params.evaporation = 0.0;
        run(&mut field, &bed, 2.5, 10.0);
        let near = field.depth_at(1.0, 0.5);
        let far = field.depth_at(13.0, 0.5);
        assert!(near > 0.0, "water spilled into the basin: {near}");
        assert!(far < near, "the front is still crossing the basin: {near} {far}");

        run(&mut field, &bed, 2.5, 2000.0);
        assert!(
            field.depth_at(13.0, 0.5) > 5.0,
            "the basin ends up level with the sea: {}",
            field.depth_at(13.0, 0.5)
        );
    }

    #[test]
    fn a_landlocked_basin_settles_below_the_sea_while_it_evaporates() {
        let (mut field, bed) = walled_sea(3.0);
        run(&mut field, &bed, 2.5, 2000.0);
        assert!(field.depth_at(13.0, 0.5) > 3.0, "the basin holds real water");

        for _ in 0..6 {
            run(&mut field, &bed, 2.5, 5000.0);
            let depth = field.depth_at(13.0, 0.5);
            assert!(
                depth > 3.0 && depth < 5.5,
                "what spills over the sill balances what the basin loses: {depth}"
            );
        }
    }

    #[test]
    fn water_left_behind_stays_and_then_evaporates() {
        let (mut field, bed) = walled_sea(2.0);
        run(&mut field, &bed, 2.5, 600.0);
        let filled = field.depth_at(13.0, 0.5);

        run(&mut field, &bed, 0.0, 1.0);
        let stranded = field.depth_at(13.0, 0.5);
        assert!(
            stranded > filled * 0.9,
            "the tide dropping does not drain the basin"
        );

        run(&mut field, &bed, 0.0, 600.0);
        assert!(
            field.depth_at(13.0, 0.5) < stranded,
            "the stranded water slowly bakes off"
        );
    }

    #[test]
    fn a_stranded_puddle_rests_above_the_retreating_sea() {
        let (mut field, bed) = walled_sea(2.0);
        run(&mut field, &bed, 2.5, 600.0);
        run(&mut field, &bed, 0.0, 10.0);
        let sea = SeaState {
            sea_level: 0.0,
            swells_enabled: false,
            fft_enabled: false,
            ..default()
        };
        let stranded = field.surface_at(&sea, &bed, 13.0, 0.5, 0.0);
        assert!(
            stranded.is_some_and(|surface| surface > sea.sea_level),
            "the basin surface sits on its own water, not buried at sea level: {stranded:?}"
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
    fn poured_water_spreads_flat_and_is_never_lost() {
        let (mut field, bed) = bowl();
        field.params.evaporation = 0.0;
        field.pour_at(-2.5, 0.5, 0.6);
        let poured: f32 = field.depths().iter().sum::<f32>();
        run(&mut field, &bed, -5.0, 60.0);
        let held: f32 = field.depths().iter().sum::<f32>();
        assert!(
            (held - poured).abs() < poured * 1.0e-3,
            "the pipes move water around without losing it: {poured} {held}"
        );
        assert!(
            field.depths().iter().all(|depth| *depth >= 0.0),
            "no cell ever dries below empty"
        );
        assert!(
            field.depth_at(-2.5, 0.5) < 0.6,
            "the puddle flattened out instead of sitting where it fell"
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

    fn dry_land() -> (FloodField, Puddle) {
        let bed = Puddle {
            ground: 1.0,
            spill: 1.0,
        };
        let mut field = FloodField::new(UVec2::splat(1), Vec2::ZERO, Vec2::splat(1.0));
        field.reset(&bed, 0.0);
        (field, bed)
    }

    #[test]
    fn a_wet_cell_keeps_rendering_until_it_drains_past_the_dry_out_point() {
        let (mut field, _) = dry_land();
        assert!(!field.ocean[0], "the cell sits above the sea");
        assert_eq!(field.render_depths()[0], 0.0, "dry land renders no water");

        field.depths[0] = 0.05;
        field.bake_off(0.0);
        assert!(field.wet[0], "a film over the dry depth turns wet");

        field.depths[0] = 0.012;
        field.delta[0] = 0.0;
        field.bake_off(0.0);
        assert!(
            field.wet[0],
            "thinning below the render depth must not flicker a wet cell dry"
        );
        assert!(
            field.render_depths()[0] >= FLOOD_DRY_DEPTH,
            "a wet cell still renders as water even while it thins"
        );

        field.depths[0] = 0.004;
        field.delta[0] = 0.0;
        field.bake_off(0.0);
        assert!(!field.wet[0], "draining past the dry-out point finally dries it");
        assert_eq!(field.render_depths()[0], 0.0);
    }

    #[test]
    fn a_film_below_the_dry_depth_never_wets() {
        let (mut field, _) = dry_land();
        field.depths[0] = 0.015;
        field.delta[0] = 0.001;
        field.bake_off(0.0);
        assert!(!field.wet[0], "a film under the dry depth is not yet water");
        assert_eq!(field.render_depths()[0], 0.0);
    }
}
