use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;

use crate::bodies::flow_edit::FlowGrid;

pub const LBM_D2Q9_E: [IVec2; 9] = [
    IVec2::ZERO,
    IVec2::new(1, 0),
    IVec2::new(1, 1),
    IVec2::new(0, 1),
    IVec2::new(-1, 1),
    IVec2::new(-1, 0),
    IVec2::new(-1, -1),
    IVec2::new(0, -1),
    IVec2::new(1, -1),
];

pub const LBM_D2Q9_W: [f32; 9] = [0.0, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25];

pub const LBM_OPPOSITE: [usize; 9] = [0, 5, 6, 7, 8, 1, 2, 3, 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbmParams {
    pub gravity: f32,
    pub lattice_speed: f32,
    pub tau: f32,
    pub bed_friction: f32,
    pub time_step: f32,
}

impl Default for LbmParams {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            lattice_speed: 1.0,
            tau: 0.8,
            bed_friction: 0.0025,
            time_step: 1.0,
        }
    }
}

impl LbmParams {
    pub fn kinematic_viscosity(&self) -> f32 {
        self.lattice_speed * self.lattice_speed * (2.0 * self.tau - 1.0) / 6.0
    }
}

pub fn lbm_equilibrium(h: f32, u: f32, v: f32, params: &LbmParams) -> [f32; 9] {
    let e2 = params.lattice_speed * params.lattice_speed;
    let inv_e2 = 1.0 / e2;
    let uu = u * u + v * v;
    let mut f_eq = [0.0f32; 9];
    f_eq[0] = h * (1.0 - 5.0 / 6.0 * params.gravity * h * inv_e2 - 2.0 / 3.0 * inv_e2 * uu);
    for index in 1..9 {
        let e = LBM_D2Q9_E[index];
        let eu = (e.x as f32 * u + e.y as f32 * v) * params.lattice_speed;
        f_eq[index] = LBM_D2Q9_W[index]
            * (params.gravity * h / 6.0 + eu / 3.0 + inv_e2 * eu * eu / 2.0 - uu / 6.0)
            * h
            * inv_e2;
    }
    f_eq
}

pub fn lbm_macroscopic(f: &[f32; 9], lattice_speed: f32) -> (f32, f32, f32) {
    let mut h = 0.0;
    let mut mx = 0.0;
    let mut my = 0.0;
    for index in 0..9 {
        h += f[index];
        mx += LBM_D2Q9_E[index].x as f32 * f[index];
        my += LBM_D2Q9_E[index].y as f32 * f[index];
    }
    if h.abs() < 1.0e-9 {
        return (0.0, 0.0, 0.0);
    }
    (h, lattice_speed * mx / h, lattice_speed * my / h)
}

pub fn lbm_stability_clamp(h: &mut f32, u: &mut f32, v: &mut f32, params: &LbmParams) {
    let e2 = params.lattice_speed * params.lattice_speed;
    let speed_sq = *u * *u + *v * *v;
    if speed_sq <= 0.0 {
        return;
    }
    let mut limit_sq = e2;
    if params.gravity > 0.0 && *h > 0.0 {
        limit_sq = limit_sq.min(params.gravity * *h);
    }
    let limit = (limit_sq * 0.99).max(0.0).sqrt();
    let speed = speed_sq.sqrt();
    if speed > limit {
        let scale = limit / speed;
        *u *= scale;
        *v *= scale;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LbmBoundary {
    Fluid,
    NoSlip,
    FreeSlip,
    Inflow,
    Outflow,
}

const LBM_MIRROR_X: [usize; 9] = [0, 5, 4, 3, 2, 1, 8, 7, 6];
const LBM_MIRROR_Y: [usize; 9] = [0, 1, 8, 7, 6, 5, 4, 3, 2];

pub struct LbmGrid {
    pub width: usize,
    pub height: usize,
    pub params: LbmParams,
    pub bed: Vec<f32>,
    pub boundary: Vec<LbmBoundary>,
    pub obstacle: Vec<bool>,
    pub inflow_velocity: Vec2,
    pub outflow_depth: f32,
    pub depth: Vec<f32>,
    pub velocity: Vec<Vec2>,
    f: Vec<[f32; 9]>,
    f_eq: Vec<[f32; 9]>,
    f_new: Vec<[f32; 9]>,
}

impl LbmGrid {
    pub fn new(width: usize, height: usize, params: LbmParams) -> Self {
        let cells = width * height;
        Self {
            width,
            height,
            params,
            bed: vec![0.0; cells],
            boundary: vec![LbmBoundary::Fluid; cells],
            obstacle: vec![false; cells],
            inflow_velocity: vec2(0.05, 0.0),
            outflow_depth: 0.05,
            depth: vec![0.0; cells],
            velocity: vec![Vec2::ZERO; cells],
            f: vec![[0.0; 9]; cells],
            f_eq: vec![[0.0; 9]; cells],
            f_new: vec![[0.0; 9]; cells],
        }
    }

    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub fn is_solid(&self, index: usize) -> bool {
        self.obstacle[index]
            || matches!(
                self.boundary[index],
                LbmBoundary::NoSlip | LbmBoundary::FreeSlip
            )
    }

    pub fn initialize(&mut self, depth: f32) {
        for cell in 0..self.width * self.height {
            if self.is_solid(cell) {
                self.depth[cell] = 0.0;
                continue;
            }
            self.depth[cell] = depth;
            self.velocity[cell] = Vec2::ZERO;
            self.f[cell] = lbm_equilibrium(depth, 0.0, 0.0, &self.params);
        }
    }

    pub fn initialize_with(&mut self, depth: &[f32], velocity: &[Vec2]) {
        let cells = self.width * self.height;
        for cell in 0..cells {
            if self.is_solid(cell) {
                self.depth[cell] = 0.0;
                self.velocity[cell] = Vec2::ZERO;
                self.f[cell] = [0.0; 9];
                continue;
            }
            let h = depth[cell].max(0.0);
            let u = velocity[cell];
            self.depth[cell] = h;
            self.velocity[cell] = u;
            self.f[cell] = lbm_equilibrium(h, u.x, u.y, &self.params);
        }
    }

    pub fn total_mass(&self) -> f32 {
        self.depth.iter().sum()
    }

    pub fn step(&mut self) {
        self.update_feq();
        self.stream_and_collide();
        self.apply_boundaries();
        self.macroscopic_and_clamp();
    }

    fn update_feq(&mut self) {
        let cells = self.width * self.height;
        for cell in 0..cells {
            if self.is_solid(cell) || self.depth[cell] <= 0.0 {
                self.f_eq[cell] = [0.0; 9];
                continue;
            }
            let velocity = self.velocity[cell];
            self.f_eq[cell] = lbm_equilibrium(
                self.depth[cell],
                velocity.x,
                velocity.y,
                &self.params,
            );
        }
    }

    fn bed_slope(&self, x: usize, y: usize) -> Vec2 {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(self.width - 1);
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(self.height - 1);
        let dx = self.bed[self.index(xp, y)] - self.bed[self.index(xm, y)];
        let dy = self.bed[self.index(x, yp)] - self.bed[self.index(x, ym)];
        let hx = if x == 0 || x == self.width - 1 { 1.0 } else { 0.5 };
        let hy = if y == 0 || y == self.height - 1 { 1.0 } else { 0.5 };
        Vec2::new(dx * hx, dy * hy)
    }

    fn cell_force(&self, x: usize, y: usize) -> Vec2 {
        let cell = self.index(x, y);
        let h = self.depth[cell];
        let u = self.velocity[cell];
        let speed = u.length();
        let slope = self.bed_slope(x, y);
        Vec2::new(
            -self.params.gravity * h * slope.x - self.params.bed_friction * u.x * speed,
            -self.params.gravity * h * slope.y - self.params.bed_friction * u.y * speed,
        )
    }

    fn free_slip_at(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return false;
        }
        let cell = self.index(x as usize, y as usize);
        self.boundary[cell] == LbmBoundary::FreeSlip && !self.obstacle[cell]
    }

    fn reflect_direction(&self, x: usize, y: usize, a: usize) -> usize {
        let e = LBM_D2Q9_E[a];
        let tx = x as i32 + e.x;
        let ty = y as i32 + e.y;
        if tx < 0 || ty < 0 || tx >= self.width as i32 || ty >= self.height as i32 {
            return LBM_OPPOSITE[a];
        }
        let target = self.index(tx as usize, ty as usize);
        if self.boundary[target] == LbmBoundary::FreeSlip && !self.obstacle[target] {
            if e.x != 0 && e.y != 0 {
                let x_wall = self.free_slip_at(tx, y as i32);
                let y_wall = self.free_slip_at(x as i32, ty);
                if x_wall && !y_wall {
                    return LBM_MIRROR_X[a];
                }
                if y_wall && !x_wall {
                    return LBM_MIRROR_Y[a];
                }
                return LBM_OPPOSITE[a];
            }
            if e.x != 0 {
                return LBM_MIRROR_X[a];
            }
            return LBM_MIRROR_Y[a];
        }
        LBM_OPPOSITE[a]
    }

    fn stream_and_collide(&mut self) {
        let inv_tau = 1.0 / self.params.tau;
        let e2 = self.params.lattice_speed * self.params.lattice_speed;
        let s = self.params.time_step / (6.0 * e2);
        for cell in &mut self.f_new {
            *cell = [0.0; 9];
        }
        for y in 0..self.height {
            for x in 0..self.width {
                let cell = self.index(x, y);
                if self.is_solid(cell) || self.depth[cell] <= 0.0 {
                    continue;
                }
                let force = self.cell_force(x, y);
                for a in 0..9 {
                    let e = LBM_D2Q9_E[a];
                    let relaxed = (1.0 - inv_tau) * self.f[cell][a]
                        + inv_tau * self.f_eq[cell][a]
                        + (e.x as f32 * force.x + e.y as f32 * force.y) * s;
                    let tx = x as i32 + e.x;
                    let ty = y as i32 + e.y;
                    let target = if tx < 0
                        || ty < 0
                        || tx >= self.width as i32
                        || ty >= self.height as i32
                    {
                        None
                    } else {
                        Some(self.index(tx as usize, ty as usize))
                    };
                    match target {
                        Some(t) if !self.is_solid(t) => self.f_new[t][a] += relaxed,
                        _ => {
                            let dir = self.reflect_direction(x, y, a);
                            self.f_new[cell][dir] += relaxed;
                        }
                    }
                }
            }
        }
        std::mem::swap(&mut self.f, &mut self.f_new);
    }

    fn zou_he(&self, cell: usize, rho: f32, ux: f32, uy: f32, unknowns: [usize; 3]) -> [f32; 9] {
        let f = self.f[cell];
        let eq = lbm_equilibrium(rho, ux, uy, &self.params);
        let mut g = f;
        for a in unknowns {
            let opposite = LBM_OPPOSITE[a];
            g[a] = f[opposite] + eq[a] - eq[opposite];
        }
        g
    }

    fn apply_boundaries(&mut self) {
        let c = self.params.lattice_speed;
        for y in 0..self.height {
            for x in 0..self.width {
                let cell = self.index(x, y);
                let west = x == 0;
                let east = x + 1 == self.width;
                let south = y == 0;
                let north = y + 1 == self.height;
                let f = self.f[cell];
                match self.boundary[cell] {
                    LbmBoundary::Inflow => {
                        let ux = self.inflow_velocity.x;
                        let uy = self.inflow_velocity.y;
                        if west {
                            let rho = (f[0] + f[3] + f[7] + 2.0 * (f[4] + f[5] + f[6]))
                                / (1.0 - ux / c).max(1.0e-3);
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [1, 2, 8]);
                        } else if east {
                            let rho = (f[0] + f[3] + f[7] + 2.0 * (f[1] + f[2] + f[8]))
                                / (1.0 + ux / c).max(1.0e-3);
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [5, 4, 6]);
                        } else if south {
                            let rho = (f[0] + f[1] + f[5] + 2.0 * (f[6] + f[7] + f[8]))
                                / (1.0 - uy / c).max(1.0e-3);
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [2, 3, 4]);
                        } else if north {
                            let rho = (f[0] + f[1] + f[5] + 2.0 * (f[2] + f[3] + f[4]))
                                / (1.0 + uy / c).max(1.0e-3);
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [6, 7, 8]);
                        }
                    }
                    LbmBoundary::Outflow => {
                        let rho = self.outflow_depth.max(1.0e-3);
                        if west {
                            let ux = c * (1.0 - (f[0] + f[3] + f[7] + 2.0 * (f[4] + f[5] + f[6])) / rho);
                            let uy =
                                c * (2.0 * (f[4] - f[6]) + f[3] - f[7]) / (rho * (1.0 - ux / c).max(1.0e-3));
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [1, 2, 8]);
                        } else if east {
                            let ux = c * ((f[0] + f[3] + f[7] + 2.0 * (f[1] + f[2] + f[8])) / rho - 1.0);
                            let uy =
                                c * (2.0 * (f[2] - f[8]) + f[3] - f[7]) / (rho * (1.0 + ux / c).max(1.0e-3));
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [5, 4, 6]);
                        } else if south {
                            let uy = c * (1.0 - (f[0] + f[1] + f[5] + 2.0 * (f[6] + f[7] + f[8])) / rho);
                            let ux =
                                c * (2.0 * (f[6] - f[8]) + f[1] - f[5]) / (rho * (1.0 - uy / c).max(1.0e-3));
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [2, 3, 4]);
                        } else if north {
                            let uy = c * ((f[0] + f[1] + f[5] + 2.0 * (f[2] + f[3] + f[4])) / rho - 1.0);
                            let ux =
                                c * (2.0 * (f[2] - f[4]) + f[1] - f[5]) / (rho * (1.0 + uy / c).max(1.0e-3));
                            self.f[cell] = self.zou_he(cell, rho, ux, uy, [6, 7, 8]);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn macroscopic_and_clamp(&mut self) {
        let cells = self.width * self.height;
        for cell in 0..cells {
            if self.is_solid(cell) {
                self.depth[cell] = 0.0;
                self.velocity[cell] = Vec2::ZERO;
                self.f[cell] = [0.0; 9];
                continue;
            }
            let (h, u, v) = lbm_macroscopic(&self.f[cell], self.params.lattice_speed);
            if h <= 0.0 || !h.is_finite() {
                self.depth[cell] = 0.0;
                self.velocity[cell] = Vec2::ZERO;
                self.f[cell] = [0.0; 9];
                continue;
            }
            let (mut hc, mut uc, mut vc) = (h, u, v);
            lbm_stability_clamp(&mut hc, &mut uc, &mut vc, &self.params);
            if uc != u || vc != v {
                let before = lbm_equilibrium(h, u, v, &self.params);
                let after = lbm_equilibrium(hc, uc, vc, &self.params);
                for a in 0..9 {
                    self.f[cell][a] += after[a] - before[a];
                }
            }
            self.depth[cell] = hc;
            self.velocity[cell] = Vec2::new(uc, vc);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType)]
pub struct LbmSimUniform {
    pub tau: f32,
    pub gravity: f32,
    pub lattice_speed: f32,
    pub bed_friction: f32,
    pub time_step: f32,
    pub inflow_x: f32,
    pub inflow_y: f32,
    pub outflow_depth: f32,
    pub width: u32,
    pub height: u32,
    pub region: u32,
    pub pad1: u32,
}

impl LbmSimUniform {
    pub fn new(grid: &LbmGrid) -> Self {
        Self {
            tau: grid.params.tau,
            gravity: grid.params.gravity,
            lattice_speed: grid.params.lattice_speed,
            bed_friction: grid.params.bed_friction,
            time_step: grid.params.time_step,
            inflow_x: grid.inflow_velocity.x,
            inflow_y: grid.inflow_velocity.y,
            outflow_depth: grid.outflow_depth,
            width: grid.width as u32,
            height: grid.height as u32,
            region: 0,
            pad1: 0,
        }
    }

    pub fn advance_region(&mut self) {
        self.region += 1;
    }
}

pub struct LbmFlowMap {
    pub width: usize,
    pub height: usize,
    pub depth: Vec<f32>,
    pub flow: Vec<Vec2>,
}

pub fn bake_flow_map(grid: &mut LbmGrid, steps: usize) -> LbmFlowMap {
    for _ in 0..steps {
        grid.step();
    }
    LbmFlowMap {
        width: grid.width,
        height: grid.height,
        depth: grid.depth.clone(),
        flow: grid.velocity.clone(),
    }
}

const CHANNEL_DEPTH: f32 = 0.05;
const CHANNEL_SPEED: f32 = 0.02;

const CHANNEL_TAU: f32 = 0.55;
const CHANNEL_SHALLOWEST_FRACTION: f32 = 0.4;

#[derive(Clone, Copy, Debug)]
pub enum ChannelCell {
    Bank,
    Water { fullness: f32, direction: Vec2 },
    Boulder,
}

pub struct ChannelShape {
    pub origin: Vec2,
    pub texel: f32,
    pub width: usize,
    pub height: usize,
    pub travel: Vec2,
    pub cells: Vec<ChannelCell>,
}

impl ChannelShape {
    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub fn world_at(&self, x: usize, y: usize) -> Vec2 {
        self.origin + (vec2(x as f32, y as f32) + Vec2::splat(0.5)) * self.texel
    }
}

pub struct ChannelFlow {
    pub grid: FlowGrid,
    pub fluid: Vec<bool>,
    pub depth: Vec<f32>,
}

impl ChannelFlow {
    pub fn mean_speed(&self) -> f32 {
        let mut total = 0.0;
        let mut wet = 0usize;
        for (cell, fluid) in self.fluid.iter().enumerate() {
            if *fluid {
                total += self.grid.flow[cell].length();
                wet += 1;
            }
        }
        if wet == 0 {
            return 0.0;
        }
        total / wet as f32
    }

    pub fn scale_by(&mut self, gain: f32) {
        for flow in &mut self.grid.flow {
            *flow *= gain;
        }
    }
}

pub fn solve_channel(shape: &ChannelShape, steps: usize) -> ChannelFlow {
    let cells = shape.width * shape.height;
    let mut grid = LbmGrid::new(
        shape.width,
        shape.height,
        LbmParams {
            tau: CHANNEL_TAU,
            ..default()
        },
    );
    let mut depth = vec![0.0f32; cells];
    let mut seed = vec![Vec2::ZERO; cells];
    let mut fluid = vec![false; cells];
    for cell in 0..cells {
        match shape.cells[cell] {
            ChannelCell::Bank => grid.boundary[cell] = LbmBoundary::NoSlip,
            ChannelCell::Boulder => grid.boundary[cell] = LbmBoundary::NoSlip,
            ChannelCell::Water { fullness, direction } => {
                fluid[cell] = true;
                depth[cell] = CHANNEL_DEPTH * fullness.clamp(CHANNEL_SHALLOWEST_FRACTION, 1.0);
                seed[cell] = direction.normalize_or_zero() * CHANNEL_SPEED;
            }
        }
    }

    let eastward = shape.travel.x.abs() >= shape.travel.y.abs();
    let upstream_low = if eastward {
        shape.travel.x >= 0.0
    } else {
        shape.travel.y >= 0.0
    };
    for y in 0..shape.height {
        for x in 0..shape.width {
            let cell = shape.index(x, y);
            if !fluid[cell] {
                continue;
            }
            let low = if eastward { x == 0 } else { y == 0 };
            let high = if eastward {
                x + 1 == shape.width
            } else {
                y + 1 == shape.height
            };
            let inflow = if upstream_low { low } else { high };
            let outflow = if upstream_low { high } else { low };
            if inflow {
                grid.boundary[cell] = LbmBoundary::Inflow;
            }
            if outflow {
                grid.boundary[cell] = LbmBoundary::Outflow;
            }
        }
    }

    grid.inflow_velocity = shape.travel.normalize_or_zero() * CHANNEL_SPEED;
    grid.outflow_depth = CHANNEL_DEPTH;
    grid.initialize_with(&depth, &seed);
    let map = bake_flow_map(&mut grid, steps);
    ChannelFlow {
        grid: FlowGrid {
            origin: shape.origin,
            texel: shape.texel,
            width: shape.width,
            height: shape.height,
            flow: map.flow,
        },
        fluid,
        depth: map.depth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (*seed >> 8) as f32 / (1u32 << 24) as f32
    }

    #[test]
    fn equilibrium_recovers_mass_and_momentum() {
        let params = LbmParams::default();
        let mut seed = 7u32;
        for _ in 0..200 {
            let h = 0.05 + pseudo_random(&mut seed) * 4.0;
            let u = (pseudo_random(&mut seed) - 0.5) * 1.5;
            let v = (pseudo_random(&mut seed) - 0.5) * 1.5;
            let f_eq = lbm_equilibrium(h, u, v, &params);
            let (h_back, u_back, v_back) = lbm_macroscopic(&f_eq, params.lattice_speed);
            assert!((h_back - h).abs() < 1.0e-4 * h.max(1.0), "mass drifted: {h} -> {h_back}");
            assert!((h_back * u_back - h * u).abs() < 1.0e-3, "x momentum drifted");
            assert!((h_back * v_back - h * v).abs() < 1.0e-3, "y momentum drifted");
        }
    }

    #[test]
    fn dry_cells_stay_dry() {
        let f = [0.0f32; 9];
        let (h, u, v) = lbm_macroscopic(&f, 1.0);
        assert_eq!((h, u, v), (0.0, 0.0, 0.0));
    }

    #[test]
    fn macroscopic_undoes_the_lattice_speed_scaling() {
        let params = LbmParams {
            lattice_speed: 2.0,
            ..default()
        };
        let f_eq = lbm_equilibrium(0.1, 0.04, -0.02, &params);
        let (h, u, v) = lbm_macroscopic(&f_eq, params.lattice_speed);
        assert!((h - 0.1).abs() < 1.0e-5, "mass: {h}");
        assert!(
            (u - 0.04).abs() < 1.0e-4,
            "x velocity came back in lattice units: {u}"
        );
        assert!(
            (v + 0.02).abs() < 1.0e-4,
            "y velocity came back in lattice units: {v}"
        );
    }

    #[test]
    fn the_outflow_recovers_a_diagonal_velocity() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.boundary[cell] = LbmBoundary::Outflow;
        }
        let (h, ux, uy) = (0.05f32, 0.03f32, 0.012f32);
        let f_eq = lbm_equilibrium(h, ux, uy, &grid.params);
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.f[cell] = f_eq;
            grid.depth[cell] = h;
            grid.velocity[cell] = vec2(ux, uy);
        }
        grid.outflow_depth = h;
        grid.apply_boundaries();
        let (h_back, u_back, v_back) = lbm_macroscopic(&grid.f[grid.index(7, 4)], 1.0);
        assert!((h_back - h).abs() < 1.0e-5, "mass: {h_back}");
        assert!(
            (u_back - ux).abs() < 1.0e-4,
            "the outflow must drain east, not suck: {u_back}"
        );
        assert!(
            (v_back - uy).abs() < 1.0e-4,
            "the transverse velocity must survive: {v_back}"
        );
    }

    #[test]
    fn the_outflow_recovers_the_drain_and_carries_the_shear() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.boundary[cell] = LbmBoundary::Outflow;
        }
        let h = 0.05f32;
        grid.outflow_depth = h;
        let mut f = lbm_equilibrium(h, 0.03, 0.012, &grid.params);
        f[2] += 0.0008;
        f[8] -= 0.0006;
        f[1] += 0.0005;
        f[3] += 0.0004;
        f[7] -= 0.0003;
        f[4] += 0.0007;
        f[5] -= 0.0005;
        f[6] += 0.0006;
        let c = grid.params.lattice_speed;
        let ux = c * ((f[0] + f[3] + f[7] + 2.0 * (f[1] + f[2] + f[8])) / h - 1.0);
        let uy = c * (2.0 * (f[2] - f[8]) + f[3] - f[7]) / (h * (1.0 + ux / c));
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.f[cell] = f;
            grid.depth[cell] = h;
            grid.velocity[cell] = vec2(0.0, 0.0);
        }
        grid.apply_boundaries();
        let (h_back, u_back, v_back) = lbm_macroscopic(&grid.f[grid.index(7, 4)], c);
        assert!((h_back - h).abs() < 1.0e-5, "mass: {h_back}");
        assert!(
            (u_back - ux).abs() < 1.0e-4,
            "the post-BC drain must match the prescribed one: {u_back} vs {ux}"
        );
        let v_expected = (f[3] - f[7]) / h + uy / 3.0;
        assert!(
            (v_back - v_expected).abs() < 1.0e-4,
            "the post-BC transverse must carry the known shear plus the equilibrium part: {v_back} vs {v_expected}"
        );
    }

    #[test]
    fn the_outflow_recovers_a_diagonal_velocity_at_lattice_speed_two() {
        let params = LbmParams {
            lattice_speed: 2.0,
            ..default()
        };
        let mut grid = LbmGrid::new(8, 8, params);
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.boundary[cell] = LbmBoundary::Outflow;
        }
        let (h, ux, uy) = (0.05f32, 0.03f32, 0.012f32);
        let f_eq = lbm_equilibrium(h, ux, uy, &grid.params);
        for y in 0..grid.height {
            let cell = grid.index(grid.width - 1, y);
            grid.f[cell] = f_eq;
            grid.depth[cell] = h;
            grid.velocity[cell] = vec2(ux, uy);
        }
        grid.outflow_depth = h;
        grid.apply_boundaries();
        let (h_back, u_back, v_back) = lbm_macroscopic(&grid.f[grid.index(7, 4)], 2.0);
        assert!((h_back - h).abs() < 1.0e-5, "mass: {h_back}");
        assert!(
            (u_back - ux).abs() < 1.0e-4,
            "the drain must survive the lattice scaling: {u_back}"
        );
        assert!(
            (v_back - uy).abs() < 1.0e-4,
            "the transverse velocity must survive the lattice scaling: {v_back}"
        );
    }

    #[test]
    fn the_inflow_drives_its_normal_on_a_south_face() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for x in 0..grid.width {
            let cell = grid.index(x, 0);
            grid.boundary[cell] = LbmBoundary::Inflow;
        }
        grid.inflow_velocity = vec2(0.01, 0.05);
        let h = 0.05f32;
        let mut f = lbm_equilibrium(h, 0.01, 0.05, &grid.params);
        f[6] += 0.0006;
        f[7] -= 0.0004;
        f[1] += 0.0003;
        for x in 0..grid.width {
            let cell = grid.index(x, 0);
            grid.f[cell] = f;
            grid.depth[cell] = h;
        }
        grid.apply_boundaries();
        let (h_back, _, v_back) = lbm_macroscopic(&grid.f[grid.index(4, 0)], grid.params.lattice_speed);
        let rho_expected =
            (f[0] + f[1] + f[5] + 2.0 * (f[6] + f[7] + f[8])) / (1.0 - grid.inflow_velocity.y);
        assert!(
            (h_back - rho_expected).abs() < 1.0e-5,
            "the inflow depth must come from the known populations: {h_back} vs {rho_expected}"
        );
        assert!(
            (v_back - 0.05).abs() < 1.0e-5,
            "the south face must drive its normal velocity: {v_back}"
        );
    }

    #[test]
    fn a_diagonal_reflects_off_the_wall_it_actually_faces() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for x in 0..grid.width {
            let cell = grid.index(x, 7);
            grid.boundary[cell] = LbmBoundary::FreeSlip;
        }
        assert_eq!(grid.reflect_direction(3, 6, 2), LBM_MIRROR_Y[2]);
        assert_eq!(grid.reflect_direction(3, 6, 4), LBM_MIRROR_Y[4]);
        assert_eq!(grid.reflect_direction(3, 6, 3), LBM_MIRROR_Y[3]);

        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for y in 0..grid.height {
            let cell = grid.index(7, y);
            grid.boundary[cell] = LbmBoundary::FreeSlip;
        }
        assert_eq!(grid.reflect_direction(6, 3, 2), LBM_MIRROR_X[2]);
        assert_eq!(grid.reflect_direction(6, 3, 8), LBM_MIRROR_X[8]);

        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for i in 0..grid.width {
            let cell = grid.index(i, 7);
            grid.boundary[cell] = LbmBoundary::FreeSlip;
        }
        for i in 0..grid.height {
            let cell = grid.index(7, i);
            grid.boundary[cell] = LbmBoundary::FreeSlip;
        }
        assert_eq!(grid.reflect_direction(6, 6, 2), LBM_OPPOSITE[2]);
    }

    #[test]
    fn viscosity_needs_tau_above_half() {
        let params = LbmParams::default();
        assert!(params.kinematic_viscosity() > 0.0);
        let unstable = LbmParams { tau: 0.5, ..params };
        assert_eq!(unstable.kinematic_viscosity(), 0.0);
    }

    #[test]
    fn clamps_hold_velocity_below_the_lattice_speed() {
        let params = LbmParams { lattice_speed: 1.0, gravity: 0.0, ..default() };
        let (mut h, mut u, mut v) = (1.0f32, 3.0f32, 4.0f32);
        lbm_stability_clamp(&mut h, &mut u, &mut v, &params);
        assert!((u * u + v * v).sqrt() < 1.0);
        assert!((u / 3.0 - v / 4.0).abs() < 1.0e-6, "the direction survives the clamp");
    }

    #[test]
    fn clamps_hold_velocity_below_the_celerity() {
        let params = LbmParams { lattice_speed: 10.0, gravity: 10.0, ..default() };
        let (mut h, mut u, mut v) = (0.01f32, 1.0f32, 0.0f32);
        lbm_stability_clamp(&mut h, &mut u, &mut v, &params);
        assert!(u * u < params.gravity * h, "the froude bound must bite first");
    }

    #[test]
    fn opposite_directions_pair_the_lattice() {
        for index in 0..9 {
            let e = LBM_D2Q9_E[index];
            let opposite = LBM_D2Q9_E[LBM_OPPOSITE[index]];
            assert_eq!(e + opposite, IVec2::ZERO);
        }
    }

    #[test]
    fn mirrors_flip_only_the_reflected_axis() {
        for index in 0..9 {
            let e = LBM_D2Q9_E[index];
            let mx = LBM_D2Q9_E[LBM_MIRROR_X[index]];
            let my = LBM_D2Q9_E[LBM_MIRROR_Y[index]];
            assert_eq!(mx, IVec2::new(-e.x, e.y));
            assert_eq!(my, IVec2::new(e.x, -e.y));
        }
    }

    fn closed_basin() -> LbmGrid {
        let mut grid = LbmGrid::new(32, 32, LbmParams::default());
        for y in 0..grid.height {
            for x in 0..grid.width {
                if x == 0 || y == 0 || x == grid.width - 1 || y == grid.height - 1 {
                    let cell = grid.index(x, y);
                    grid.boundary[cell] = LbmBoundary::NoSlip;
                }
            }
        }
        grid.initialize(0.05);
        grid
    }

    #[test]
    fn a_closed_basin_conserves_mass_while_sloshing() {
        let mut grid = closed_basin();
        for y in 0..grid.height {
            for x in 0..grid.width {
                let cell = grid.index(x, y);
                grid.bed[cell] = -0.0005 * x as f32;
            }
        }
        let before = grid.total_mass();
        for _ in 0..2000 {
            grid.step();
        }
        let after = grid.total_mass();
        assert!(((after - before) / before).abs() < 1.0e-4);
        assert!(grid.depth.iter().all(|h| h.is_finite()));
        assert!(grid.velocity.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn a_tilted_bed_settles_to_a_flat_surface() {
        let mut grid = closed_basin();
        for y in 0..grid.height {
            for x in 0..grid.width {
                let cell = grid.index(x, y);
                grid.bed[cell] = -0.001 * x as f32;
            }
        }
        for _ in 0..3000 {
            grid.step();
        }
        let mut max_speed = 0.0f32;
        for y in 1..grid.height - 1 {
            for x in 1..grid.width - 1 {
                max_speed = max_speed.max(grid.velocity[grid.index(x, y)].length());
            }
        }
        assert!(max_speed < 0.05, "the sloshing must settle, got {max_speed}");
        let shallow = grid.depth[grid.index(1, 16)];
        let deep = grid.depth[grid.index(30, 16)];
        assert!(
            (deep - shallow - 0.029).abs() < 0.009,
            "the free surface must flatten: deep {deep} shallow {shallow}"
        );
    }

    #[test]
    fn the_inflow_recovers_its_prescribed_velocity() {
        let mut grid = LbmGrid::new(48, 24, LbmParams { tau: 0.9, ..default() });
        for y in 0..grid.height {
            for x in 0..grid.width {
                if y == 0 || y == grid.height - 1 {
                    let cell = grid.index(x, y);
                    grid.boundary[cell] = LbmBoundary::NoSlip;
                }
            }
            let west = grid.index(0, y);
            let east = grid.index(grid.width - 1, y);
            grid.boundary[west] = LbmBoundary::Inflow;
            grid.boundary[east] = LbmBoundary::Outflow;
        }
        grid.inflow_velocity = vec2(0.05, 0.0);
        grid.outflow_depth = 0.05;
        grid.initialize(0.05);
        for _ in 0..50 {
            grid.step();
        }
        let probe = grid.velocity[grid.index(0, 12)];
        assert!((probe.x - 0.05).abs() < 1.0e-3, "got {probe}");
        assert!(probe.y.abs() < 1.0e-3);
    }

    #[test]
    fn a_cylinder_wake_stays_finite_over_five_thousand_steps() {
        let mut grid = LbmGrid::new(96, 48, LbmParams { tau: 0.52, ..default() });
        for y in 0..grid.height {
            for x in 0..grid.width {
                if y == 0 || y == grid.height - 1 {
                    let cell = grid.index(x, y);
                    grid.boundary[cell] = LbmBoundary::NoSlip;
                }
            }
            let west = grid.index(0, y);
            let east = grid.index(grid.width - 1, y);
            grid.boundary[west] = LbmBoundary::Inflow;
            grid.boundary[east] = LbmBoundary::Outflow;
        }
        let centre = IVec2::new(24, 24);
        for y in 0..grid.height {
            for x in 0..grid.width {
                let dx = x as i32 - centre.x;
                let dy = y as i32 - centre.y;
                if dx * dx + dy * dy <= 25 {
                    let cell = grid.index(x, y);
                    grid.obstacle[cell] = true;
                }
            }
        }
        grid.inflow_velocity = vec2(0.1, 0.0);
        grid.outflow_depth = 0.05;
        grid.initialize(0.05);
        for _ in 0..5000 {
            grid.step();
        }
        assert!(grid.depth.iter().all(|h| h.is_finite()));
        assert!(grid.velocity.iter().all(|v| v.is_finite()));
        let max_speed = grid.velocity.iter().map(|v| v.length()).fold(0.0f32, f32::max);
        assert!(max_speed < 1.0, "the wake blew up: {max_speed}");
        let wake = (40..80)
            .map(|x| grid.velocity[grid.index(x, 24)].y.abs())
            .fold(0.0f32, f32::max);
        assert!(wake > 0.005, "the wake carries no transverse motion: {wake}");
    }

    #[test]
    fn the_sim_uniform_matches_the_shader_struct() {
        assert_eq!(LbmSimUniform::min_size().get(), 48);
        let source = include_str!("../shaders/water/lbm_swe.wesl");
        for field in [
            "tau",
            "gravity",
            "lattice_speed",
            "bed_friction",
            "time_step",
            "inflow_x",
            "inflow_y",
            "outflow_depth",
            "width",
            "height",
            "region",
        ] {
            assert!(source.contains(&format!("{field}:")), "{field} missing");
        }
    }

    #[test]
    fn the_shader_mirrors_the_lattice_tables() {
        let source = include_str!("../shaders/water/lbm_swe.wesl");
        assert!(source.contains("0.0, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25"));
        assert!(source.contains("0u, 5u, 6u, 7u, 8u, 1u, 2u, 3u, 4u"));
        assert!(source.contains("0u, 5u, 4u, 3u, 2u, 1u, 8u, 7u, 6u"));
        assert!(source.contains("0u, 1u, 8u, 7u, 6u, 5u, 4u, 3u, 2u"));
        assert!(source.contains("1.0 - 5.0 / 6.0 * lbm_sim.gravity * h * inv_e2 - 2.0 / 3.0 * inv_e2 * uu"));
        assert!(!source.contains("cell >= lbm_cells()"));
        assert!(source.contains("gid.x >= lbm_sim.width || gid.y >= lbm_sim.height"));
        assert!(source.contains("let north = y + 1u == lbm_sim.height;"));
        for face in [
            "array<u32, 3>(1u, 2u, 8u)",
            "array<u32, 3>(5u, 4u, 6u)",
            "array<u32, 3>(2u, 3u, 4u)",
            "array<u32, 3>(6u, 7u, 8u)",
        ] {
            assert!(source.contains(face), "{face} missing");
        }
        assert!(source.contains("c * (2.0 * (f[4] - f[6]) + f[3] - f[7]) / (rho * max(1.0 - ux / c, 1.0e-3))"));
        assert!(source.contains("c * (2.0 * (f[2] - f[8]) + f[3] - f[7]) / (rho * max(1.0 + ux / c, 1.0e-3))"));
        assert!(source.contains("c * (2.0 * (f[6] - f[8]) + f[1] - f[5]) / (rho * max(1.0 - uy / c, 1.0e-3))"));
        assert!(source.contains("c * (2.0 * (f[2] - f[4]) + f[1] - f[5]) / (rho * max(1.0 + uy / c, 1.0e-3))"));
        assert!(!source.contains("(c * c)"));
    }

    #[test]
    fn the_north_outflow_recovers_a_diagonal_velocity() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for x in 0..grid.width {
            let cell = grid.index(x, grid.height - 1);
            grid.boundary[cell] = LbmBoundary::Outflow;
        }
        let (h, ux, uy) = (0.05f32, 0.012f32, 0.03f32);
        let f_eq = lbm_equilibrium(h, ux, uy, &grid.params);
        for x in 0..grid.width {
            let cell = grid.index(x, grid.height - 1);
            grid.f[cell] = f_eq;
            grid.depth[cell] = h;
            grid.velocity[cell] = vec2(ux, uy);
        }
        grid.outflow_depth = h;
        grid.apply_boundaries();
        let (h_back, u_back, v_back) = lbm_macroscopic(&grid.f[grid.index(4, 7)], 1.0);
        assert!((h_back - h).abs() < 1.0e-5, "mass: {h_back}");
        assert!(
            (u_back - ux).abs() < 1.0e-4,
            "the transverse velocity must survive: {u_back}"
        );
        assert!(
            (v_back - uy).abs() < 1.0e-4,
            "the outflow must drain north, not suck: {v_back}"
        );
    }

    #[test]
    fn an_inflow_at_the_outflow_stays_finite() {
        let mut grid = LbmGrid::new(8, 8, LbmParams::default());
        for x in 0..grid.width {
            let cell = grid.index(x, grid.height - 1);
            grid.boundary[cell] = LbmBoundary::Outflow;
            grid.f[cell] = [0.0; 9];
            grid.depth[cell] = 0.05;
        }
        grid.outflow_depth = 0.05;
        grid.apply_boundaries();
        assert!(
            grid.f.iter().all(|pop| pop.iter().all(|v| v.is_finite())),
            "a reversed outflow must not divide by zero"
        );
    }

    fn straight_channel() -> ChannelShape {
        let width = 24usize;
        let height = 60usize;
        let mut cells = vec![ChannelCell::Bank; width * height];
        for y in 0..height {
            for x in 8..16 {
                cells[y * width + x] = ChannelCell::Water {
                    fullness: 1.0,
                    direction: Vec2::Y,
                };
            }
        }
        ChannelShape {
            origin: Vec2::ZERO,
            texel: 0.5,
            width,
            height,
            travel: Vec2::Y,
            cells,
        }
    }

    #[test]
    fn initialize_with_seeds_mass_and_momentum() {
        let mut grid = LbmGrid::new(4, 4, LbmParams::default());
        let boulder = grid.index(0, 0);
        grid.boundary[boulder] = LbmBoundary::NoSlip;
        grid.initialize_with(&vec![0.05; 16], &vec![vec2(0.02, 0.0); 16]);
        assert_eq!(grid.depth[grid.index(0, 0)], 0.0, "a boulder stays dry");
        assert_eq!(grid.velocity[grid.index(0, 0)], Vec2::ZERO);
        let (h, u, v) = lbm_macroscopic(&grid.f[grid.index(2, 2)], 1.0);
        assert!((h - 0.05).abs() < 1.0e-5, "seeded mass: {h}");
        assert!((u - 0.02).abs() < 1.0e-4, "seeded momentum: {u}");
        assert!(v.abs() < 1.0e-6, "seeded sideways: {v}");
    }

    #[test]
    fn the_channel_solver_carries_the_current_end_to_end() {
        let solved = solve_channel(&straight_channel(), 300);
        assert!(
            solved.grid.flow.iter().all(|flow| flow.is_finite()),
            "the solve blew up"
        );
        let inlet = solved.grid.flow[solved.grid.index(12, 2)].length();
        let outlet = solved.grid.flow[solved.grid.index(12, 57)].length();
        assert!(inlet > 0.0, "the inflow must push");
        assert!(
            outlet > inlet * 0.5,
            "the current must reach the outflow: {inlet} -> {outlet}"
        );
    }

    #[test]
    fn the_channel_solver_refuses_banks_and_boulders() {
        let mut shape = straight_channel();
        for y in 28..33 {
            for x in 10..14 {
                shape.cells[y * shape.width + x] = ChannelCell::Boulder;
            }
        }
        let solved = solve_channel(&shape, 200);
        assert!(!solved.fluid[solved.grid.index(12, 30)]);
        assert!(!solved.fluid[solved.grid.index(2, 30)]);
        assert!(solved.grid.flow[solved.grid.index(12, 30)].length() < 1.0e-6);
    }

    #[test]
    fn a_shallow_bar_runs_faster_than_deep_water() {
        let deep = straight_channel();
        let mut shallow = straight_channel();
        let width = shallow.width;
        for y in 26..35 {
            for x in 8..16 {
                shallow.cells[y * width + x] = ChannelCell::Water {
                    fullness: 0.3,
                    direction: Vec2::Y,
                };
            }
        }
        let flat = solve_channel(&deep, 300);
        let barred = solve_channel(&shallow, 300);
        let over = barred.grid.flow[barred.grid.index(12, 30)].length();
        let open = flat.grid.flow[flat.grid.index(12, 30)].length();
        assert!(
            over > open * 1.2,
            "continuity must hurry the shallow bar: {over} vs {open}"
        );
    }
}
