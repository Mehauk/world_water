use bevy::prelude::*;

pub const SWE_WALL_EPSILON: f32 = 1.0e-3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SWEParams {
    pub gravity: f32,
    pub texel: f32,
    pub time_step: f32,
}

impl Default for SWEParams {
    fn default() -> Self {
        Self {
            gravity: 9.81,
            texel: 1.0,
            time_step: 1.0 / 60.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SWEGrid {
    pub width: usize,
    pub height: usize,
    pub origin: Vec2,
    pub params: SWEParams,
    pub depth: Vec<f32>,
    pub terrain: Vec<f32>,
    pub velocity: Vec<Vec2>,
    pub wall_x: Vec<bool>,
    pub wall_y: Vec<bool>,
    next_depth: Vec<f32>,
    next_velocity: Vec<Vec2>,
    flux_scale: Vec<f32>,
}

impl SWEGrid {
    pub fn new(width: usize, height: usize, params: SWEParams) -> Self {
        let cells = width * height;
        Self {
            width,
            height,
            origin: Vec2::ZERO,
            params,
            depth: vec![0.0; cells],
            terrain: vec![0.0; cells],
            velocity: vec![Vec2::ZERO; cells],
            wall_x: vec![false; cells],
            wall_y: vec![false; cells],
            next_depth: vec![0.0; cells],
            next_velocity: vec![Vec2::ZERO; cells],
            flux_scale: vec![1.0; cells],
        }
    }

    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }
}

fn face_is_wall(depth: &[f32], terrain: &[f32], left: usize, right: usize) -> bool {
    let dry_left = depth[left] <= SWE_WALL_EPSILON;
    let dry_right = depth[right] <= SWE_WALL_EPSILON;
    let left_high = terrain[left] > terrain[right] + depth[right];
    let right_high = terrain[right] > terrain[left] + depth[left];
    (dry_left && left_high) || (dry_right && right_high)
}

pub fn swe_compute_walls(grid: &mut SWEGrid) {
    for cell in 0..grid.width * grid.height {
        grid.wall_x[cell] = false;
        grid.wall_y[cell] = false;
    }
    for y in 0..grid.height {
        for x in 1..grid.width {
            let west = grid.index(x - 1, y);
            let east = grid.index(x, y);
            grid.wall_x[east] = face_is_wall(&grid.depth, &grid.terrain, west, east);
        }
    }
    for y in 1..grid.height {
        for x in 0..grid.width {
            let below = grid.index(x, y - 1);
            let above = grid.index(x, y);
            grid.wall_y[above] = face_is_wall(&grid.depth, &grid.terrain, below, above);
        }
    }
}

fn upwind(velocity: f32, downstream: f32, here: f32) -> f32 {
    if velocity <= 0.0 { downstream } else { here }
}

fn face_flux(velocity: f32, downstream: f32, here: f32, scale: f32) -> f32 {
    let speed = velocity.abs().min(1.0 / scale);
    speed.copysign(velocity) * upwind(velocity, downstream, here)
}

fn integrated_depth_scratch(grid: &mut SWEGrid) {
    if grid.next_depth.len() != grid.depth.len() {
        grid.next_depth = vec![0.0; grid.depth.len()];
    }
    if grid.flux_scale.len() != grid.depth.len() {
        grid.flux_scale = vec![1.0; grid.depth.len()];
    }
}

fn face_fluxes(
    grid: &SWEGrid,
    x: usize,
    y: usize,
    scale: f32,
    east_open: bool,
    west_open: bool,
    north_open: bool,
    south_open: bool,
) -> (f32, f32, f32, f32) {
    let cell = grid.index(x, y);
    let east = if east_open {
        let face = grid.index(x + 1, y);
        face_flux(grid.velocity[face].x, grid.depth[face], grid.depth[cell], scale)
    } else {
        0.0
    };
    let west = if west_open {
        let face = grid.index(x - 1, y);
        face_flux(grid.velocity[cell].x, grid.depth[cell], grid.depth[face], scale)
    } else {
        0.0
    };
    let north = if north_open {
        let face = grid.index(x, y + 1);
        face_flux(grid.velocity[face].y, grid.depth[face], grid.depth[cell], scale)
    } else {
        0.0
    };
    let south = if south_open {
        let face = grid.index(x, y - 1);
        face_flux(grid.velocity[cell].y, grid.depth[cell], grid.depth[face], scale)
    } else {
        0.0
    };
    (east, west, north, south)
}

fn outflow_scale(
    fluxes: (f32, f32, f32, f32),
    here: f32,
    scale: f32,
) -> f32 {
    let (east, west, north, south) = fluxes;
    let outflow = east.max(0.0) + (-west).max(0.0) + north.max(0.0) + (-south).max(0.0);
    let demand = outflow * scale;
    if demand > here {
        here / demand.max(1.0e-6)
    } else {
        1.0
    }
}

fn limit_fluxes(grid: &SWEGrid, x: usize, y: usize, fluxes: (f32, f32, f32, f32)) -> (f32, f32, f32, f32) {
    let cell = grid.index(x, y);
    let (east, west, north, south) = fluxes;
    let east = if east > 0.0 {
        east * grid.flux_scale[cell]
    } else if east < 0.0 {
        east * grid.flux_scale[grid.index(x + 1, y)]
    } else {
        east
    };
    let west = if west > 0.0 {
        west * grid.flux_scale[grid.index(x - 1, y)]
    } else if west < 0.0 {
        west * grid.flux_scale[cell]
    } else {
        west
    };
    let north = if north > 0.0 {
        north * grid.flux_scale[cell]
    } else if north < 0.0 {
        north * grid.flux_scale[grid.index(x, y + 1)]
    } else {
        north
    };
    let south = if south > 0.0 {
        south * grid.flux_scale[grid.index(x, y - 1)]
    } else if south < 0.0 {
        south * grid.flux_scale[cell]
    } else {
        south
    };
    (east, west, north, south)
}

pub fn swe_integrate_height(grid: &mut SWEGrid, rain: &[f32]) {
    let scale = grid.params.time_step / grid.params.texel;
    integrated_depth_scratch(grid);
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let fluxes = face_fluxes(
                grid,
                x,
                y,
                scale,
                x + 1 < grid.width && !grid.wall_x[grid.index(x + 1, y)],
                x > 0 && !grid.wall_x[cell],
                y + 1 < grid.height && !grid.wall_y[grid.index(x, y + 1)],
                y > 0 && !grid.wall_y[cell],
            );
            grid.flux_scale[cell] = outflow_scale(fluxes, grid.depth[cell], scale);
        }
    }
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let fluxes = face_fluxes(
                grid,
                x,
                y,
                scale,
                x + 1 < grid.width && !grid.wall_x[grid.index(x + 1, y)],
                x > 0 && !grid.wall_x[cell],
                y + 1 < grid.height && !grid.wall_y[grid.index(x, y + 1)],
                y > 0 && !grid.wall_y[cell],
            );
            let (east, west, north, south) = limit_fluxes(grid, x, y, fluxes);
            grid.next_depth[cell] =
                (grid.depth[cell] - scale * (east - west + north - south) + rain[cell]).max(0.0);
        }
    }
    std::mem::swap(&mut grid.depth, &mut grid.next_depth);
}

pub fn swe_apply_pressure(grid: &mut SWEGrid) {
    let scale = grid.params.gravity * grid.params.time_step / grid.params.texel;
    for y in 0..grid.height {
        for x in 1..grid.width {
            let face = grid.index(x, y);
            if grid.wall_x[face] {
                continue;
            }
            let west = grid.index(x - 1, y);
            let gradient =
                grid.depth[face] + grid.terrain[face] - grid.depth[west] - grid.terrain[west];
            grid.velocity[face].x -= scale * gradient;
        }
    }
    for y in 1..grid.height {
        for x in 0..grid.width {
            let face = grid.index(x, y);
            if grid.wall_y[face] {
                continue;
            }
            let below = grid.index(x, y - 1);
            let gradient =
                grid.depth[face] + grid.terrain[face] - grid.depth[below] - grid.terrain[below];
            grid.velocity[face].y -= scale * gradient;
        }
    }
}

pub fn swe_zero_wall_faces(grid: &mut SWEGrid) {
    for cell in 0..grid.width * grid.height {
        if grid.wall_x[cell] {
            grid.velocity[cell].x = 0.0;
        }
        if grid.wall_y[cell] {
            grid.velocity[cell].y = 0.0;
        }
    }
}

pub const SWE_VELOCITY_DAMPING: f32 = 0.999;
pub const SWE_BED_FRICTION: f32 = 0.2;
pub const SWE_CFL_NUMBER: f32 = 0.5;

fn velocity_scratch(grid: &mut SWEGrid) {
    if grid.next_velocity.len() != grid.velocity.len() {
        grid.next_velocity = vec![Vec2::ZERO; grid.velocity.len()];
    }
}

fn sample_u(grid: &SWEGrid, p: Vec2) -> f32 {
    let g = vec2(p.x, p.y - 0.5);
    let x0 = g.x.floor();
    let y0 = g.y.floor();
    let fx = g.x - x0;
    let fy = g.y - y0;
    let a = grid.velocity[clamped(grid, x0 as i32, y0 as i32)].x;
    let b = grid.velocity[clamped(grid, x0 as i32 + 1, y0 as i32)].x;
    let c = grid.velocity[clamped(grid, x0 as i32, y0 as i32 + 1)].x;
    let d = grid.velocity[clamped(grid, x0 as i32 + 1, y0 as i32 + 1)].x;
    (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy
}

fn sample_v(grid: &SWEGrid, p: Vec2) -> f32 {
    let g = vec2(p.x - 0.5, p.y);
    let x0 = g.x.floor();
    let y0 = g.y.floor();
    let fx = g.x - x0;
    let fy = g.y - y0;
    let a = grid.velocity[clamped(grid, x0 as i32, y0 as i32)].y;
    let b = grid.velocity[clamped(grid, x0 as i32 + 1, y0 as i32)].y;
    let c = grid.velocity[clamped(grid, x0 as i32, y0 as i32 + 1)].y;
    let d = grid.velocity[clamped(grid, x0 as i32 + 1, y0 as i32 + 1)].y;
    (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy
}

pub fn swe_advect_velocity(grid: &mut SWEGrid) {
    let scale = grid.params.time_step / grid.params.texel;
    velocity_scratch(grid);
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let vel = grid.velocity[cell];
            let v_at_u = (grid.velocity[clamped(grid, x as i32 - 1, y as i32)].y
                + vel.y
                + grid.velocity[clamped(grid, x as i32 - 1, y as i32 + 1)].y
                + grid.velocity[clamped(grid, x as i32, y as i32 + 1)].y)
                * 0.25;
            let u_at_v = (grid.velocity[clamped(grid, x as i32, y as i32 - 1)].x
                + vel.x
                + grid.velocity[clamped(grid, x as i32 + 1, y as i32 - 1)].x
                + grid.velocity[clamped(grid, x as i32 + 1, y as i32)].x)
                * 0.25;
            let u_back = vec2(x as f32, y as f32 + 0.5) - scale * vec2(vel.x, v_at_u);
            let v_back = vec2(x as f32 + 0.5, y as f32) - scale * vec2(u_at_v, vel.y);
            grid.next_velocity[cell] = vec2(sample_u(grid, u_back), sample_v(grid, v_back));
        }
    }
    std::mem::swap(&mut grid.velocity, &mut grid.next_velocity);
}

pub fn swe_apply_bed_friction(grid: &mut SWEGrid) {
    let drag = grid.params.time_step * SWE_BED_FRICTION;
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let here = grid.depth[cell];
            let depth_u = 0.5 * (grid.depth[clamped(grid, x as i32 - 1, y as i32)] + here);
            let depth_v = 0.5 * (grid.depth[clamped(grid, x as i32, y as i32 - 1)] + here);
            grid.velocity[cell].x *= depth_u / (depth_u + drag);
            grid.velocity[cell].y *= depth_v / (depth_v + drag);
        }
    }
}

pub fn swe_clamp_velocity(grid: &mut SWEGrid) {
    let limit = SWE_CFL_NUMBER * grid.params.texel / grid.params.time_step;
    for velocity in &mut grid.velocity {
        let speed = velocity.length();
        if speed > limit {
            *velocity *= limit / speed;
        }
    }
}

pub fn swe_step(grid: &mut SWEGrid, rain: &[f32]) {
    swe_compute_walls(grid);
    swe_integrate_height(grid, rain);
    swe_advect_velocity(grid);
    swe_apply_bed_friction(grid);
    swe_apply_pressure(grid);
    swe_clamp_velocity(grid);
    swe_zero_wall_faces(grid);
    for velocity in &mut grid.velocity {
        *velocity *= SWE_VELOCITY_DAMPING;
    }
}

pub fn swe_total_volume(grid: &SWEGrid) -> f32 {
    grid.depth.iter().sum()
}

pub const SWE_PARTICLE_CAPACITY: usize = 65536;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SWEParticleParams {
    pub volume: f32,
    pub drag: f32,
    pub gravity: f32,
    pub step_height: f32,
}

impl Default for SWEParticleParams {
    fn default() -> Self {
        Self {
            volume: 0.02,
            drag: 0.1,
            gravity: 9.81,
            step_height: 0.25,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SWEParticles {
    pub params: SWEParticleParams,
    pub position: Vec<Vec3>,
    pub velocity: Vec<Vec3>,
    pub lifetime: Vec<f32>,
    pub alive: usize,
    pub waterfall_x: Vec<bool>,
    pub waterfall_y: Vec<bool>,
    spawn_debt_x: Vec<f32>,
    spawn_debt_y: Vec<f32>,
    pool_u: Vec<f32>,
    pool_v: Vec<f32>,
    pool_h: Vec<f32>,
}

impl SWEParticles {
    pub fn new(grid: &SWEGrid, params: SWEParticleParams) -> Self {
        let cells = grid.width * grid.height;
        Self {
            params,
            position: vec![Vec3::ZERO; SWE_PARTICLE_CAPACITY],
            velocity: vec![Vec3::ZERO; SWE_PARTICLE_CAPACITY],
            lifetime: vec![-1.0; SWE_PARTICLE_CAPACITY],
            alive: 0,
            waterfall_x: vec![false; cells],
            waterfall_y: vec![false; cells],
            spawn_debt_x: vec![0.0; cells],
            spawn_debt_y: vec![0.0; cells],
            pool_u: vec![0.0; cells],
            pool_v: vec![0.0; cells],
            pool_h: vec![0.0; cells],
        }
    }

    pub fn active(&self) -> impl Iterator<Item = &Vec3> {
        self.position[..self.alive].iter()
    }

    pub fn total_volume(&self) -> f32 {
        let debt: f32 = self
            .spawn_debt_x
            .iter()
            .chain(self.spawn_debt_y.iter())
            .sum();
        self.alive as f32 * self.params.volume + debt
    }
}

fn spawn_run(
    particles: &mut SWEParticles,
    slot_start: usize,
    count: usize,
    origin: Vec3,
    drift: Vec3,
) {
    for offset in 0..count {
        let slot = slot_start + offset;
        particles.position[slot] = origin;
        particles.velocity[slot] = drift;
        particles.lifetime[slot] = 1.0;
    }
    particles.alive = slot_start + count;
}

pub fn swe_create_particles(grid: &mut SWEGrid, particles: &mut SWEParticles) {
    for cell in 0..grid.width * grid.height {
        particles.waterfall_x[cell] = false;
        particles.waterfall_y[cell] = false;
    }
    let dt = grid.params.time_step;
    let texel = grid.params.texel;
    let volume = particles.params.volume;
    let step = particles.params.step_height;
    for y in 0..grid.height {
        for x in 1..grid.width {
            let face = grid.index(x, y);
            if grid.wall_x[face] {
                continue;
            }
            let west = grid.index(x - 1, y);
            let u = grid.velocity[face].x;
            let up = if u >= 0.0 { west } else { face };
            let down = if u >= 0.0 { face } else { west };
            let drops = grid.terrain[up] > grid.terrain[down] + step;
            if !(drops && grid.depth[up] > SWE_WALL_EPSILON && u != 0.0) {
                continue;
            }
            let flux = (u.abs() * dt * texel * grid.depth[up]).min(grid.depth[up] * texel * texel);
            let count = ((particles.spawn_debt_x[face] + flux) / volume) as usize;
            if particles.alive + count > SWE_PARTICLE_CAPACITY {
                continue;
            }
            particles.waterfall_x[face] = true;
            grid.depth[up] = (grid.depth[up] - flux / (texel * texel)).max(0.0);
            particles.spawn_debt_x[face] += flux - count as f32 * volume;
            let surface = grid.terrain[up] + grid.depth[up];
            spawn_run(
                particles,
                particles.alive,
                count,
                vec3(
                    grid.origin.x + x as f32 * texel,
                    surface,
                    grid.origin.y + y as f32 * texel,
                ),
                vec3(u, 0.0, 0.0),
            );
        }
    }
    for y in 1..grid.height {
        for x in 0..grid.width {
            let face = grid.index(x, y);
            if grid.wall_y[face] {
                continue;
            }
            let south = grid.index(x, y - 1);
            let v = grid.velocity[face].y;
            let up = if v >= 0.0 { south } else { face };
            let down = if v >= 0.0 { face } else { south };
            let drops = grid.terrain[up] > grid.terrain[down] + step;
            if !(drops && grid.depth[up] > SWE_WALL_EPSILON && v != 0.0) {
                continue;
            }
            let flux = (v.abs() * dt * texel * grid.depth[up]).min(grid.depth[up] * texel * texel);
            let count = ((particles.spawn_debt_y[face] + flux) / volume) as usize;
            if particles.alive + count > SWE_PARTICLE_CAPACITY {
                continue;
            }
            particles.waterfall_y[face] = true;
            grid.depth[up] = (grid.depth[up] - flux / (texel * texel)).max(0.0);
            particles.spawn_debt_y[face] += flux - count as f32 * volume;
            let surface = grid.terrain[up] + grid.depth[up];
            spawn_run(
                particles,
                particles.alive,
                count,
                vec3(
                    grid.origin.x + x as f32 * texel,
                    surface,
                    grid.origin.y + y as f32 * texel,
                ),
                vec3(0.0, 0.0, v),
            );
        }
    }
}

pub fn swe_advance_particles(grid: &mut SWEGrid, particles: &mut SWEParticles) {
    let dt = grid.params.time_step;
    let texel = grid.params.texel;
    let volume = particles.params.volume;
    let gravity = particles.params.gravity;
    let drag = particles.params.drag;
    let cells = grid.width * grid.height;
    if particles.pool_u.len() != cells {
        particles.pool_u = vec![0.0; cells];
        particles.pool_v = vec![0.0; cells];
        particles.pool_h = vec![0.0; cells];
    }
    particles.pool_u.iter_mut().for_each(|value| *value = 0.0);
    particles.pool_v.iter_mut().for_each(|value| *value = 0.0);
    particles.pool_h.iter_mut().for_each(|value| *value = 0.0);
    for slot in 0..particles.alive {
        if particles.lifetime[slot] <= 0.0 {
            continue;
        }
        let mut vel = particles.velocity[slot];
        let speed = vel.length();
        let coefficient = drag * speed;
        vel = (vel + vec3(0.0, -gravity * dt, 0.0)) / (1.0 + coefficient * dt);
        let mut pos = particles.position[slot] + vel * dt;
        let cx = (((pos.x - grid.origin.x) / texel).floor() as i32).clamp(0, grid.width as i32 - 1) as usize;
        let cy = (((pos.z - grid.origin.y) / texel).floor() as i32).clamp(0, grid.height as i32 - 1) as usize;
        let cell = grid.index(cx, cy);
        let surface = grid.terrain[cell] + grid.depth[cell];
        if pos.y <= surface {
            pos.y = surface;
            particles.lifetime[slot] = -1.0;
            particles.pool_h[cell] += volume;
            particles.pool_u[cell] += vel.x * volume;
            particles.pool_v[cell] += vel.z * volume;
        }
        particles.position[slot] = pos;
        particles.velocity[slot] = vel;
    }
    for cell in 0..grid.width * grid.height {
        if particles.pool_h[cell] <= 0.0 {
            continue;
        }
        let old_depth = grid.depth[cell];
        let new_depth = old_depth + particles.pool_h[cell] / (texel * texel);
        grid.depth[cell] = new_depth;
        let face = grid.velocity[cell];
        let mass = old_depth * texel * texel + particles.pool_h[cell];
        if mass > 0.0 {
            grid.velocity[cell] = vec2(
                (face.x * old_depth * texel * texel + particles.pool_u[cell]) / mass,
                (face.y * old_depth * texel * texel + particles.pool_v[cell]) / mass,
            );
        }
    }
}

pub fn swe_compact_particles(particles: &mut SWEParticles) {
    let mut keep = 0;
    for slot in 0..particles.alive {
        if particles.lifetime[slot] > 0.0 {
            particles.position.swap(slot, keep);
            particles.velocity.swap(slot, keep);
            particles.lifetime.swap(slot, keep);
            keep += 1;
        }
    }
    particles.alive = keep;
}

pub fn swe_apply_wind(grid: &mut SWEGrid, stress_over_rho: Vec2, dt: f32) {
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let here = grid.depth[cell];
            let depth_u = 0.5 * (grid.depth[clamped(grid, x as i32 - 1, y as i32)] + here);
            let depth_v = 0.5 * (grid.depth[clamped(grid, x as i32, y as i32 - 1)] + here);
            if depth_u > 1.0e-3 {
                grid.velocity[cell].x += stress_over_rho.x * (dt / depth_u.max(0.01));
            }
            if depth_v > 1.0e-3 {
                grid.velocity[cell].y += stress_over_rho.y * (dt / depth_v.max(0.01));
            }
        }
    }
}

pub fn swe_step_with_particles(grid: &mut SWEGrid, particles: &mut SWEParticles, rain: &[f32]) {
    swe_compute_walls(grid);
    swe_create_particles(grid, particles);
    swe_integrate_height_blocked(grid, rain, particles);
    swe_advect_velocity(grid);
    swe_apply_bed_friction(grid);
    swe_apply_pressure(grid);
    swe_clamp_velocity(grid);
    swe_zero_wall_faces(grid);
    for velocity in &mut grid.velocity {
        *velocity *= SWE_VELOCITY_DAMPING;
    }
    swe_advance_particles(grid, particles);
}

fn waterfall_face_open(
    grid: &SWEGrid,
    particles: &SWEParticles,
    x: usize,
    y: usize,
) -> (bool, bool, bool, bool) {
    let cell = grid.index(x, y);
    (
        x + 1 < grid.width
            && !grid.wall_x[grid.index(x + 1, y)]
            && !particles.waterfall_x[grid.index(x + 1, y)],
        x > 0 && !grid.wall_x[cell] && !particles.waterfall_x[cell],
        y + 1 < grid.height
            && !grid.wall_y[grid.index(x, y + 1)]
            && !particles.waterfall_y[grid.index(x, y + 1)],
        y > 0 && !grid.wall_y[cell] && !particles.waterfall_y[cell],
    )
}

fn swe_integrate_height_blocked(grid: &mut SWEGrid, rain: &[f32], particles: &SWEParticles) {
    let scale = grid.params.time_step / grid.params.texel;
    integrated_depth_scratch(grid);
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let (east_open, west_open, north_open, south_open) =
                waterfall_face_open(grid, particles, x, y);
            let fluxes =
                face_fluxes(grid, x, y, scale, east_open, west_open, north_open, south_open);
            grid.flux_scale[cell] = outflow_scale(fluxes, grid.depth[cell], scale);
        }
    }
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let (east_open, west_open, north_open, south_open) =
                waterfall_face_open(grid, particles, x, y);
            let fluxes =
                face_fluxes(grid, x, y, scale, east_open, west_open, north_open, south_open);
            let (east, west, north, south) = limit_fluxes(grid, x, y, fluxes);
            grid.next_depth[cell] =
                (grid.depth[cell] - scale * (east - west + north - south) + rain[cell]).max(0.0);
        }
    }
    std::mem::swap(&mut grid.depth, &mut grid.next_depth);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FoamParams {
    pub trap_min: f32,
    pub trap_max: f32,
    pub trap_scale: f32,
    pub steep_min: f32,
    pub steep_max: f32,
    pub steep_scale: f32,
    pub diffusion: f32,
    pub dissipation: f32,
}

impl Default for FoamParams {
    fn default() -> Self {
        Self {
            trap_min: 0.5,
            trap_max: 2.0,
            trap_scale: 0.5,
            steep_min: 0.25,
            steep_max: 1.5,
            steep_scale: 0.5,
            diffusion: 0.2,
            dissipation: 0.01,
        }
    }
}

pub fn foam_clamping_func(intensity: f32, minimum: f32, maximum: f32) -> f32 {
    (maximum.min(intensity) - minimum.min(intensity)) / (maximum - minimum)
}

fn clamped(grid: &SWEGrid, x: i32, y: i32) -> usize {
    let cx = x.clamp(0, grid.width as i32 - 1) as usize;
    let cy = y.clamp(0, grid.height as i32 - 1) as usize;
    grid.index(cx, cy)
}

pub fn foam_generate(grid: &SWEGrid, foam: &[f32], params: &FoamParams) -> Vec<f32> {
    let over_dx = 1.0 / grid.params.texel;
    let mut next = foam.to_vec();
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let flow = grid.velocity[cell];
            let shear = vec2(
                grid.velocity[clamped(grid, x as i32, y as i32 + 1)].x - flow.x,
                grid.velocity[clamped(grid, x as i32 + 1, y as i32)].y - flow.y,
            );
            let trap = foam_clamping_func(shear.length(), params.trap_min, params.trap_max)
                * params.trap_scale;
            let eta = |x: i32, y: i32| {
                grid.depth[clamped(grid, x, y)] + grid.terrain[clamped(grid, x, y)]
            };
            let eta11 = eta(x as i32, y as i32);
            let eta01 = eta(x as i32 - 1, y as i32);
            let eta10 = eta(x as i32, y as i32 - 1);
            let eta21 = eta(x as i32 + 1, y as i32);
            let eta12 = eta(x as i32, y as i32 + 1);
            let mut grad_x = eta11 - eta01;
            if (eta21 - eta11).abs() > (eta11 - eta01).abs() {
                grad_x = eta21 - eta11;
            }
            let mut grad_y = eta11 - eta10;
            if (eta12 - eta11).abs() > (eta11 - eta10).abs() {
                grad_y = eta12 - eta11;
            }
            let steep = foam_clamping_func(
                vec2(over_dx * grad_x, over_dx * grad_y).length(),
                params.steep_min,
                params.steep_max,
            ) * params.steep_scale;
            next[cell] = (foam[cell] + trap + steep).clamp(0.0, 1.0);
        }
    }
    next
}

pub fn foam_diffuse(grid: &SWEGrid, foam: &[f32], params: &FoamParams) -> Vec<f32> {
    let mut next = foam.to_vec();
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let value = foam[cell];
            let west = foam[clamped(grid, x as i32 - 1, y as i32)];
            let east = foam[clamped(grid, x as i32 + 1, y as i32)];
            let south = foam[clamped(grid, x as i32, y as i32 - 1)];
            let north = foam[clamped(grid, x as i32, y as i32 + 1)];
            let laplacian = west + east + south + north - 4.0 * value;
            next[cell] =
                (value + params.diffusion * laplacian - params.dissipation * value).clamp(0.0, 1.0);
        }
    }
    next
}

fn foam_sample(grid: &SWEGrid, foam: &[f32], p: Vec2) -> f32 {
    let x0 = p.x.floor();
    let y0 = p.y.floor();
    let fx = p.x - x0;
    let fy = p.y - y0;
    let a = foam[clamped(grid, x0 as i32, y0 as i32)];
    let b = foam[clamped(grid, x0 as i32 + 1, y0 as i32)];
    let c = foam[clamped(grid, x0 as i32, y0 as i32 + 1)];
    let d = foam[clamped(grid, x0 as i32 + 1, y0 as i32 + 1)];
    (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy
}

pub fn foam_advect(grid: &SWEGrid, foam: &[f32]) -> Vec<f32> {
    let scale = grid.params.time_step / grid.params.texel;
    let mut next = foam.to_vec();
    for y in 0..grid.height {
        for x in 0..grid.width {
            let cell = grid.index(x, y);
            let back = vec2(x as f32, y as f32) - scale * grid.velocity[cell];
            next[cell] = foam_sample(grid, foam, back);
        }
    }
    next
}

pub fn foam_step(grid: &SWEGrid, foam: &mut Vec<f32>, params: &FoamParams) {
    let generated = foam_generate(grid, foam, params);
    let diffused = foam_diffuse(grid, &generated, params);
    *foam = foam_advect(grid, &diffused);
}

pub fn swe_seed_velocity(grid: &mut SWEGrid, origin: Vec2, flow: &dyn Fn(Vec2) -> Vec2) {
    let texel = grid.params.texel;
    for y in 0..grid.height {
        for x in 0..grid.width {
            let u = flow(origin + vec2(x as f32 * texel, (y as f32 + 0.5) * texel)).x;
            let v = flow(origin + vec2((x as f32 + 0.5) * texel, y as f32 * texel)).y;
            let cell = grid.index(x, y);
            grid.velocity[cell] = vec2(u, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_wet_grid_has_no_walls() {
        let mut grid = SWEGrid::new(8, 8, SWEParams::default());
        grid.depth = vec![0.5; 64];
        swe_compute_walls(&mut grid);
        assert!(grid.wall_x.iter().all(|w| !*w));
        assert!(grid.wall_y.iter().all(|w| !*w));
    }

    #[test]
    fn a_dry_step_is_a_wall_and_a_wet_step_is_not() {
        let mut grid = SWEGrid::new(4, 4, SWEParams::default());
        grid.depth = vec![0.5; 16];
        let step = grid.index(2, 0);
        grid.depth[step] = 0.0;
        grid.terrain[step] = 1.0;
        swe_compute_walls(&mut grid);
        assert!(
            grid.wall_x[grid.index(2, 0)],
            "a dry high cell blocks its face"
        );

        let mut wet = SWEGrid::new(4, 4, SWEParams::default());
        wet.depth = vec![0.5; 16];
        wet.terrain[grid.index(2, 0)] = 0.4;
        swe_compute_walls(&mut wet);
        assert!(
            !wet.wall_x[grid.index(2, 0)],
            "a step under water is not a wall"
        );
    }

    #[test]
    fn upwind_picks_the_upstream_neighbour() {
        assert_eq!(upwind(-1.0, 0.25, 0.5), 0.25);
        assert_eq!(upwind(1.0, 0.25, 0.5), 0.5);
    }

    #[test]
    fn a_closed_basin_conserves_volume() {
        let mut grid = SWEGrid::new(32, 32, SWEParams::default());
        for y in 0..32 {
            for x in 0..32 {
                let cell = grid.index(x, y);
                if x == 0 || y == 0 || x == 31 || y == 31 {
                    grid.terrain[cell] = 10.0;
                } else {
                    grid.depth[cell] = 0.5;
                }
            }
        }
        let bump = grid.index(16, 16);
        grid.depth[bump] = 1.0;
        let rain = vec![0.0; 32 * 32];
        let before = swe_total_volume(&grid);
        for _ in 0..3600 {
            swe_step(&mut grid, &rain);
        }
        let after = swe_total_volume(&grid);
        assert!(
            ((after - before) / before).abs() < 1.0e-3,
            "volume drifted: {before} -> {after}"
        );
    }

    #[test]
    fn a_fast_outflow_cannot_create_mass() {
        let mut grid = SWEGrid::new(3, 1, SWEParams::default());
        let left = grid.index(0, 0);
        let right = grid.index(1, 0);
        grid.depth[left] = 0.01;
        grid.velocity[right] = vec2(1000.0, 0.0);
        let rain = vec![0.0; 3];
        let before = swe_total_volume(&grid);
        swe_integrate_height(&mut grid, &rain);
        let after = swe_total_volume(&grid);
        assert!(
            (after - before).abs() < 1.0e-6,
            "a thin film drained by a huge flux must move, not multiply: {before} -> {after}"
        );
    }

    #[test]
    fn a_cell_draining_through_four_faces_cannot_create_mass() {
        let mut grid = SWEGrid::new(3, 3, SWEParams::default());
        let center = grid.index(1, 1);
        grid.depth[center] = 0.01;
        let east_face = grid.index(2, 1);
        let west_face = grid.index(1, 1);
        let north_face = grid.index(1, 2);
        let south_face = grid.index(1, 0);
        grid.velocity[east_face] = vec2(1000.0, 0.0);
        grid.velocity[west_face] = vec2(-1000.0, 0.0);
        grid.velocity[north_face] = vec2(0.0, 1000.0);
        grid.velocity[south_face] = vec2(0.0, -1000.0);
        let rain = vec![0.0; 9];
        let before = swe_total_volume(&grid);
        swe_integrate_height(&mut grid, &rain);
        let after = swe_total_volume(&grid);
        assert!(
            (after - before).abs() < 1.0e-6,
            "a cell draining four ways must move its water, not multiply it: {before} -> {after}"
        );
        assert!(grid.depth.iter().all(|depth| *depth >= 0.0));
        assert!(grid.depth[center] < 1.0e-6, "the film is fully drained");
    }

    #[test]
    fn wind_driven_films_stay_bounded() {
        let mut grid = SWEGrid::new(8, 8, SWEParams::default());
        grid.depth = vec![0.002; 64];
        let wind = vec2(1.0, 0.0);
        let dt = grid.params.time_step;
        let rain = vec![0.0; 64];
        for _ in 0..600 {
            swe_apply_wind(&mut grid, wind, dt);
            swe_step(&mut grid, &rain);
        }
        let limit = SWE_CFL_NUMBER * grid.params.texel / grid.params.time_step;
        let fastest = grid
            .velocity
            .iter()
            .map(|v| v.length())
            .fold(0.0f32, f32::max);
        assert!(
            grid.velocity.iter().all(|v| v.is_finite()) && fastest <= limit,
            "no cell may outrun the CFL limit: {fastest} > {limit}"
        );
        assert!(
            fastest < 10.0,
            "bed friction must hold a storm-driven film far below the CFL limit: {fastest}"
        );
    }

    #[test]
    fn the_shaders_mirror_the_grid_algebra() {
        let walls = include_str!("../shaders/water/swe_boundaries.wesl");
        assert!(walls.contains("terrain_left > terrain_right + depth_right"));
        assert!(walls.contains("swe_wf_x[cell] = 0u"));
        assert!(walls.contains("swe_wf_y[cell] = 0u"));
        let height = include_str!("../shaders/water/swe_height.wesl");
        assert!(height.contains("if (velocity <= 0.0)"));
        assert!(height.contains("east - west + north - south"));
        let velocity = include_str!("../shaders/water/swe_velocity.wesl");
        assert!(velocity.contains("swe.gravity * swe.time_step / swe.texel"));
        assert!(velocity.contains("swe.time_step / max(depth_u, 0.01)"));
        assert!(velocity.contains("swe_sample_u(u_back)"));
        assert!(velocity.contains("swe_sample_v(v_back)"));
        assert!(height.contains("min(abs(velocity), 1.0 / scale)"));
        assert!(velocity.contains("depth_u / (depth_u + swe.time_step * SWE_BED_FRICTION)"));
        assert!(velocity.contains("SWE_CFL_NUMBER * swe.texel / swe.time_step"));
        assert!(height.contains("swe_wf_x[cell + 1u] == 0u"));
        assert!(height.contains("swe_wf_y[cell] == 0u"));
        for source in [walls, height, velocity] {
            assert!(source.contains("wind_x: f32"), "SweSim must be one struct");
            assert!(source.contains("wind_y: f32"), "SweSim must be one struct");
        }
        let particles = include_str!("../shaders/water/swe_particles.wesl");
        assert!(particles.contains("min(flux, up_depth * sim.texel * sim.texel)"));
        assert!(particles.contains("swe_debt[debt] + flux - f32(count) * sim.particle_volume"));
        assert!(particles.contains("let available = max(up_depth - drain, 0.0)"));
        assert!(particles.contains("swe_face_flux(available, u)"));
        assert!(particles.contains("vec3<f32>(sim.origin.x + origin.x, surface, sim.origin.y + origin.y)"));
        assert!(particles.contains("vec3<f32>(0.0, -sim.gravity * sim.time_step, 0.0)"));
        assert!(particles.contains("(p.x - sim.origin.x) / sim.texel"));
        assert!(particles.contains("(p.z - sim.origin.y) / sim.texel"));
        assert!(particles.contains("if (p.y <= surface)"));
        assert!(particles.contains("SWE_FIXED_SCALE: f32 = 65536.0"));
        assert!(particles.contains("i32(round(v.x * sim.particle_volume * SWE_FIXED_SCALE))"));
        assert!(particles.contains("sim.particle_volume * SWE_FIXED_SCALE"));
        assert!(particles.contains("depth * area + pool_h"));
        assert!(particles.contains("abs(face_velocity)"));
        assert!(particles.contains("if (u < 0.0)"));
        assert!(particles.contains("if (v < 0.0)"));
        assert!(particles.contains("atomicStore(&swe_args[SWE_ARG_ALIVE], kept)"));
        assert!(particles.contains("atomicStore(&swe_args[SWE_ARG_KEPT], 0u)"));
        assert!(particles.contains("swe_pos[slot] = swe_pos_next[slot]"));
        let foam = include_str!("../shaders/water/foam_sim.wesl");
        assert!(
            foam.contains(
                "(min(maximum, intensity) - min(minimum, intensity)) / (maximum - minimum)"
            )
        );
        assert!(foam.contains("foam_clamping_func(length(shear)"));
        assert!(foam.contains("abs(eta21 - eta11) > abs(eta11 - eta01)"));
        assert!(foam.contains("west + east + south + north - 4.0 * value"));
    }

    #[test]
    fn a_rotational_vortex_still_foams() {
        let mut grid = SWEGrid::new(16, 16, SWEParams::default());
        grid.depth = vec![0.5; 256];
        for y in 0..16 {
            for x in 0..16 {
                let cell = grid.index(x, y);
                grid.velocity[cell] = vec2(y as f32 - 8.0, -(x as f32 - 8.0));
            }
        }
        let foam = vec![0.0; 256];
        let generated = foam_generate(&grid, &foam, &FoamParams::default());
        let max_foam = generated.iter().fold(0.0f32, |m, f| m.max(*f));
        assert!(
            max_foam > 0.0,
            "du/dy = -dv/dx cancels in a scalar sum but not in a norm"
        );
    }

    #[test]
    fn a_steep_wave_front_generates_foam() {
        let mut grid = SWEGrid::new(32, 8, SWEParams::default());
        grid.depth = vec![0.5; 256];
        for y in 0..8 {
            for x in 16..32 {
                let cell = grid.index(x, y);
                grid.depth[cell] = 1.0;
            }
        }
        let foam = vec![0.0; 256];
        let generated = foam_generate(&grid, &foam, &FoamParams::default());
        assert!(
            generated[grid.index(15, 4)] > 0.0,
            "the west side of the front foams"
        );
        assert!(
            generated[grid.index(16, 4)] > 0.0,
            "the east side of the front foams"
        );
        assert_eq!(generated[grid.index(5, 4)], 0.0, "flat water does not foam");
    }

    #[test]
    fn foam_advects_with_the_flow() {
        let mut grid = SWEGrid::new(32, 8, SWEParams::default());
        grid.velocity = vec![vec2(1.0, 0.0); 256];
        let mut foam = vec![0.0; 256];
        foam[grid.index(10, 4)] = 1.0;
        for _ in 0..60 {
            foam = foam_advect(&grid, &foam);
        }
        assert!(
            foam[grid.index(11, 4)] > 0.3,
            "the blob rides the current: {}",
            foam[grid.index(11, 4)]
        );
        assert!(foam[grid.index(11, 4)] > foam[grid.index(9, 4)]);
    }

    #[test]
    fn foam_diffuses_and_dissipates() {
        let grid = SWEGrid::new(16, 16, SWEParams::default());
        let mut foam = vec![0.0; 256];
        foam[grid.index(8, 8)] = 1.0;
        let spread = foam_diffuse(
            &grid,
            &foam,
            &FoamParams {
                dissipation: 0.0,
                ..default()
            },
        );
        assert!(spread[grid.index(7, 8)] > 0.0, "foam spreads to neighbours");
        assert!(spread[grid.index(8, 8)] < 1.0);
        let decayed = foam_diffuse(
            &grid,
            &foam,
            &FoamParams {
                diffusion: 0.0,
                dissipation: 0.5,
                ..default()
            },
        );
        assert!((decayed[grid.index(8, 8)] - 0.5).abs() < 1.0e-5);
    }

    #[test]
    fn the_baked_flow_seeds_the_staggered_velocity() {
        let mut grid = SWEGrid::new(8, 8, SWEParams::default());
        grid.depth = vec![0.5; 64];
        swe_seed_velocity(&mut grid, vec2(10.0, 20.0), &|p| p);
        assert_eq!(
            grid.velocity[grid.index(3, 4)],
            vec2(13.0, 24.0),
            "u lands on the west face centre and v on the south face centre"
        );
        let rain = vec![0.0; 64];
        for _ in 0..60 {
            swe_step(&mut grid, &rain);
        }
        assert!(
            grid.velocity.iter().all(|v| v.is_finite()) && grid.depth.iter().all(|d| d.is_finite()),
            "the seeded field stays finite"
        );
    }

    #[test]
    fn wind_setup_tilts_a_closed_basin_downwind() {
        let mut grid = SWEGrid::new(64, 8, SWEParams::default());
        grid.depth = vec![1.0; 64 * 8];
        let wind = vec2(3.0e-3, 0.0);
        let dt = grid.params.time_step;
        let rain = vec![0.0; 64 * 8];
        for _ in 0..6000 {
            swe_apply_wind(&mut grid, wind, dt);
            swe_step(&mut grid, &rain);
        }
        let mut windward = 0.0f32;
        let mut leeward = 0.0f32;
        for y in 0..8 {
            for x in 0..8 {
                windward += grid.depth[y * 64 + x];
            }
            for x in 56..64 {
                leeward += grid.depth[y * 64 + x];
            }
        }
        windward /= 64.0;
        leeward /= 64.0;
        assert!(
            leeward > windward + 0.002,
            "wind must pile water on the leeward shore: {leeward} vs {windward}"
        );
    }

    #[test]
    fn rain_fills_a_dry_bowl() {
        let mut grid = SWEGrid::new(16, 16, SWEParams::default());
        for y in 0..16 {
            for x in 0..16 {
                let d = (x as f32 - 7.5).abs().max((y as f32 - 7.5).abs());
                let cell = grid.index(x, y);
                grid.terrain[cell] = (d - 4.0).max(0.0);
            }
        }
        let rain = vec![0.02; 256];
        for _ in 0..600 {
            swe_step(&mut grid, &rain);
        }
        let centre = grid.depth[grid.index(8, 8)];
        assert!(centre > 0.01, "rain collects in the bowl: {centre}");
    }

    #[test]
    fn a_waterfall_moves_water_over_the_step() {
        let mut grid = SWEGrid::new(32, 16, SWEParams::default());
        for y in 0..16 {
            for x in 0..32 {
                let cell = grid.index(x, y);
                if x < 16 {
                    grid.terrain[cell] = 1.0;
                    grid.depth[cell] = 0.5;
                }
                if x == 0 || y == 0 || x == 31 || y == 15 {
                    grid.terrain[cell] += 10.0;
                    grid.depth[cell] = 0.0;
                }
            }
        }
        let initial = swe_total_volume(&grid);
        let mut particles = SWEParticles::new(&grid, SWEParticleParams::default());
        let rain = vec![0.0; 32 * 16];
        for step in 0..3600 {
            swe_step_with_particles(&mut grid, &mut particles, &rain);
            if step % 5 == 4 {
                swe_compact_particles(&mut particles);
            }
        }
        let mut basin = 0.0;
        for y in 1..15 {
            for x in 17..31 {
                basin += grid.depth[grid.index(x, y)];
            }
        }
        assert!(basin > 50.0, "the lower pool must fill: {basin}");
        let total = swe_total_volume(&grid) + particles.total_volume();
        assert!(
            ((total - initial) / initial).abs() < 1.0e-3,
            "volume drifted: {initial} -> {total}"
        );
        let momentum = (17..24)
            .map(|x| grid.velocity[grid.index(x, 8)].x)
            .fold(0.0f32, f32::max);
        assert!(
            momentum > 0.1,
            "the deposits must carry momentum: {momentum}"
        );
    }

    #[test]
    fn a_trickle_accumulates_debt_and_emits() {
        let mut grid = SWEGrid::new(2, 1, SWEParams::default());
        grid.terrain[0] = 1.0;
        grid.depth[0] = 0.1;
        grid.velocity[1] = vec2(0.5, 0.0);
        let mut particles = SWEParticles::new(&grid, SWEParticleParams::default());
        swe_compute_walls(&mut grid);
        let initial = swe_total_volume(&grid);
        swe_create_particles(&mut grid, &mut particles);
        assert_eq!(
            particles.alive, 0,
            "one step of trickle is below one particle"
        );
        assert!(
            particles.spawn_debt_x[1] > 0.0,
            "a sub-particle flux must bank into debt"
        );
        for _ in 0..60 {
            swe_create_particles(&mut grid, &mut particles);
        }
        assert!(
            particles.alive > 0,
            "the debt must eventually emit particles"
        );
        let total = swe_total_volume(&grid) + particles.total_volume();
        assert!(
            (total - initial).abs() < 1.0e-6,
            "volume drifted: {initial} -> {total}"
        );
    }

    #[test]
    fn a_stopped_waterfall_reopens_the_face() {
        let mut grid = SWEGrid::new(2, 1, SWEParams::default());
        grid.terrain[0] = 1.0;
        grid.depth[0] = 0.05;
        grid.velocity[1] = vec2(1.0, 0.0);
        let mut particles = SWEParticles::new(&grid, SWEParticleParams::default());
        swe_compute_walls(&mut grid);
        swe_create_particles(&mut grid, &mut particles);
        assert!(
            particles.waterfall_x[1],
            "a wet step flows as a waterfall"
        );
        for _ in 0..600 {
            swe_create_particles(&mut grid, &mut particles);
        }
        assert!(
            !particles.waterfall_x[1],
            "a drained crest must release the face"
        );
    }

    #[test]
    fn two_faces_cannot_drain_a_cell_below_zero() {
        let mut grid = SWEGrid::new(3, 3, SWEParams::default());
        let up = grid.index(1, 1);
        grid.terrain[up] = 1.0;
        grid.depth[up] = 0.01;
        let east_face = grid.index(2, 1);
        grid.velocity[east_face] = vec2(100.0, 0.0);
        grid.velocity[up] = vec2(0.0, -100.0);
        let mut particles = SWEParticles::new(&grid, SWEParticleParams::default());
        swe_compute_walls(&mut grid);
        let initial = swe_total_volume(&grid);
        swe_create_particles(&mut grid, &mut particles);
        assert_eq!(grid.depth[up], 0.0, "the cell must drain dry, not negative");
        let total = swe_total_volume(&grid) + particles.total_volume();
        assert!(
            (total - initial).abs() < 1.0e-6,
            "volume drifted: {initial} -> {total}"
        );
    }

    #[test]
    fn deposited_particles_blend_momentum_by_mass() {
        let mut grid = SWEGrid::new(4, 4, SWEParams::default());
        grid.depth = vec![1.0; 16];
        grid.velocity = vec![vec2(1.0, 0.0); 16];
        let mut particles = SWEParticles::new(
            &grid,
            SWEParticleParams {
                volume: 0.5,
                drag: 0.0,
                ..default()
            },
        );
        particles.alive = 1;
        particles.position[0] = vec3(1.5, -1.0, 1.5);
        particles.velocity[0] = vec3(3.0, 0.0, 0.0);
        particles.lifetime[0] = 1.0;
        swe_advance_particles(&mut grid, &mut particles);
        let cell = grid.index(1, 1);
        assert!((grid.depth[cell] - 1.5).abs() < 1.0e-4);
        assert!((grid.velocity[cell].x - (1.0 + 1.5) / 1.5).abs() < 1.0e-3);
        assert!(particles.lifetime[0] <= 0.0, "a deposited particle dies");
    }

    #[test]
    fn compaction_drops_dead_particles() {
        let grid = SWEGrid::new(4, 4, SWEParams::default());
        let mut particles = SWEParticles::new(&grid, SWEParticleParams::default());
        particles.alive = 3;
        particles.lifetime[0] = 1.0;
        particles.lifetime[1] = -1.0;
        particles.lifetime[2] = 1.0;
        swe_compact_particles(&mut particles);
        assert_eq!(particles.alive, 2);
        assert!(particles.lifetime[..2].iter().all(|l| *l > 0.0));
    }

    #[test]
    fn a_pile_settles_flat() {
        let mut grid = SWEGrid::new(16, 16, SWEParams::default());
        grid.depth = vec![0.5; 256];
        let pile = grid.index(8, 8);
        grid.depth[pile] = 2.0;
        let rain = vec![0.0; 256];
        for _ in 0..3600 {
            swe_step(&mut grid, &rain);
        }
        let spread = grid
            .depth
            .iter()
            .fold((f32::MAX, 0.0f32), |acc, h| (acc.0.min(*h), acc.1.max(*h)));
        assert!(
            spread.1 - spread.0 < 0.05,
            "the surface must flatten: {spread:?}"
        );
    }
}
