const LBM_BOUNDARY_FLUID: u32 = 0u;
const LBM_BOUNDARY_NO_SLIP: u32 = 1u;
const LBM_BOUNDARY_FREE_SLIP: u32 = 2u;
const LBM_BOUNDARY_INFLOW: u32 = 3u;
const LBM_BOUNDARY_OUTFLOW: u32 = 4u;

const LBM_REGION_EQ: u32 = 2u;

const LBM_E: array<vec2<f32>, 9> = array<vec2<f32>, 9>(
    vec2<f32>(0.0, 0.0),
    vec2<f32>(1.0, 0.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(0.0, 1.0),
    vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0, 0.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(0.0, -1.0),
    vec2<f32>(1.0, -1.0),
);
const LBM_W: array<f32, 9> = array<f32, 9>(0.0, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25, 1.0, 0.25);
const LBM_OPP: array<u32, 9> = array<u32, 9>(0u, 5u, 6u, 7u, 8u, 1u, 2u, 3u, 4u);
const LBM_MIRROR_X: array<u32, 9> = array<u32, 9>(0u, 5u, 4u, 3u, 2u, 1u, 8u, 7u, 6u);
const LBM_MIRROR_Y: array<u32, 9> = array<u32, 9>(0u, 1u, 8u, 7u, 6u, 5u, 4u, 3u, 2u);

struct LbmSim {
    tau: f32,
    gravity: f32,
    lattice_speed: f32,
    bed_friction: f32,
    time_step: f32,
    inflow_x: f32,
    inflow_y: f32,
    outflow_depth: f32,
    width: u32,
    height: u32,
    region: u32,
    pad1: u32,
}

@group(0) @binding(0)
var<uniform> lbm_sim: LbmSim;

@group(0) @binding(1)
var<storage, read_write> lbm_pop: array<vec4<f32>>;

@group(0) @binding(2)
var<storage, read> lbm_bed: array<f32>;

@group(0) @binding(3)
var<storage, read> lbm_solid: array<u32>;

@group(0) @binding(4)
var<storage, read> lbm_boundary: array<u32>;

@group(0) @binding(5)
var<storage, read_write> lbm_depth: array<f32>;

@group(0) @binding(6)
var<storage, read_write> lbm_velocity: array<vec2<f32>>;

fn lbm_cells() -> u32 {
    return lbm_sim.width * lbm_sim.height;
}

fn lbm_cell(x: u32, y: u32) -> u32 {
    return y * lbm_sim.width + x;
}

fn lbm_read_region() -> u32 {
    return lbm_sim.region % 2u;
}

fn lbm_write_region() -> u32 {
    return (lbm_sim.region + 1u) % 2u;
}

fn lbm_word(region: u32, cell: u32, a: u32) -> u32 {
    return (region * lbm_cells() + cell) * 3u + a / 4u;
}

fn lbm_get(region: u32, cell: u32, a: u32) -> f32 {
    let word = lbm_pop[lbm_word(region, cell, a)];
    let parts = array<f32, 4>(word.x, word.y, word.z, word.w);
    return parts[a % 4u];
}

fn lbm_set(region: u32, cell: u32, a: u32, value: f32) {
    let word = lbm_pop[lbm_word(region, cell, a)];
    var parts = array<f32, 4>(word.x, word.y, word.z, word.w);
    parts[a % 4u] = value;
    lbm_pop[lbm_word(region, cell, a)] = vec4<f32>(parts[0], parts[1], parts[2], parts[3]);
}

fn lbm_zero(region: u32, cell: u32) {
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        lbm_set(region, cell, a, 0.0);
    }
}

fn lbm_is_solid(cell: u32) -> bool {
    return lbm_solid[cell] != 0u
        || lbm_boundary[cell] == LBM_BOUNDARY_NO_SLIP
        || lbm_boundary[cell] == LBM_BOUNDARY_FREE_SLIP;
}

fn lbm_is_dry(cell: u32) -> bool {
    return lbm_depth[cell] <= 0.0;
}

fn lbm_equilibrium(h: f32, u: f32, v: f32) -> array<f32, 9> {
    let e2 = lbm_sim.lattice_speed * lbm_sim.lattice_speed;
    let inv_e2 = 1.0 / e2;
    let uu = u * u + v * v;
    var f: array<f32, 9>;
    f[0] = h * (1.0 - 5.0 / 6.0 * lbm_sim.gravity * h * inv_e2 - 2.0 / 3.0 * inv_e2 * uu);
    for (var a: u32 = 1u; a < 9u; a = a + 1u) {
        let eu = dot(LBM_E[a], vec2<f32>(u, v)) * lbm_sim.lattice_speed;
        f[a] = LBM_W[a]
            * (lbm_sim.gravity * h / 6.0 + eu / 3.0 + inv_e2 * eu * eu / 2.0 - uu / 6.0)
            * h
            * inv_e2;
    }
    return f;
}

fn lbm_moment(region: u32, cell: u32) -> vec3<f32> {
    var h = 0.0;
    var mx = 0.0;
    var my = 0.0;
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        let f = lbm_get(region, cell, a);
        h = h + f;
        mx = mx + LBM_E[a].x * f;
        my = my + LBM_E[a].y * f;
    }
    if (abs(h) < 1.0e-9) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    return vec3<f32>(h, lbm_sim.lattice_speed * mx / h, lbm_sim.lattice_speed * my / h);
}

fn lbm_clamp(h: f32, u: f32, v: f32) -> vec2<f32> {
    let e2 = lbm_sim.lattice_speed * lbm_sim.lattice_speed;
    let speed_sq = u * u + v * v;
    if (speed_sq <= 0.0) {
        return vec2<f32>(u, v);
    }
    var limit_sq = e2;
    if (lbm_sim.gravity > 0.0 && h > 0.0) {
        limit_sq = min(limit_sq, lbm_sim.gravity * h);
    }
    let limit = sqrt(max(limit_sq * 0.99, 0.0));
    let speed = sqrt(speed_sq);
    if (speed > limit) {
        return vec2<f32>(u * limit / speed, v * limit / speed);
    }
    return vec2<f32>(u, v);
}

fn lbm_force(cell: u32) -> vec2<f32> {
    let x = cell % lbm_sim.width;
    let y = cell / lbm_sim.width;
    let xm = select(x - 1u, 0u, x == 0u);
    let xp = min(x + 1u, lbm_sim.width - 1u);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = min(y + 1u, lbm_sim.height - 1u);
    let hx = select(0.5, 1.0, x == 0u || x == lbm_sim.width - 1u);
    let hy = select(0.5, 1.0, y == 0u || y == lbm_sim.height - 1u);
    let dx = (lbm_bed[lbm_cell(xp, y)] - lbm_bed[lbm_cell(xm, y)]) * hx;
    let dy = (lbm_bed[lbm_cell(x, yp)] - lbm_bed[lbm_cell(x, ym)]) * hy;
    let u = lbm_velocity[cell];
    let h = lbm_depth[cell];
    let speed = length(u);
    return vec2<f32>(
        -lbm_sim.gravity * h * dx - lbm_sim.bed_friction * u.x * speed,
        -lbm_sim.gravity * h * dy - lbm_sim.bed_friction * u.y * speed,
    );
}

fn lbm_relax(region: u32, cell: u32, a: u32, force: vec2<f32>) -> f32 {
    let e2 = lbm_sim.lattice_speed * lbm_sim.lattice_speed;
    let s = lbm_sim.time_step / (6.0 * e2);
    let inv_tau = 1.0 / lbm_sim.tau;
    return (1.0 - inv_tau) * lbm_get(region, cell, a)
        + inv_tau * lbm_get(LBM_REGION_EQ, cell, a)
        + dot(LBM_E[a], force) * s;
}

fn lbm_blocked(origin: u32, a: u32) -> bool {
    let tx = i32(origin % lbm_sim.width) + i32(LBM_E[a].x);
    let ty = i32(origin / lbm_sim.width) + i32(LBM_E[a].y);
    if (tx < 0 || ty < 0 || u32(tx) >= lbm_sim.width || u32(ty) >= lbm_sim.height) {
        return true;
    }
    return lbm_is_solid(lbm_cell(u32(tx), u32(ty)));
}

fn lbm_free_slip_at(x: u32, y: u32) -> bool {
    if (x >= lbm_sim.width || y >= lbm_sim.height) {
        return false;
    }
    let cell = lbm_cell(x, y);
    return lbm_solid[cell] == 0u && lbm_boundary[cell] == LBM_BOUNDARY_FREE_SLIP;
}

fn lbm_reflect(origin: u32, a: u32) -> u32 {
    let ox = origin % lbm_sim.width;
    let oy = origin / lbm_sim.width;
    let tx = i32(ox) + i32(LBM_E[a].x);
    let ty = i32(oy) + i32(LBM_E[a].y);
    if (tx < 0 || ty < 0 || u32(tx) >= lbm_sim.width || u32(ty) >= lbm_sim.height) {
        return LBM_OPP[a];
    }
    let wall = lbm_cell(u32(tx), u32(ty));
    if (lbm_solid[wall] == 0u && lbm_boundary[wall] == LBM_BOUNDARY_FREE_SLIP) {
        if (LBM_E[a].x != 0.0 && LBM_E[a].y != 0.0) {
            let x_wall = lbm_free_slip_at(u32(tx), oy);
            let y_wall = lbm_free_slip_at(ox, u32(ty));
            if (x_wall && !y_wall) {
                return LBM_MIRROR_X[a];
            }
            if (y_wall && !x_wall) {
                return LBM_MIRROR_Y[a];
            }
            return LBM_OPP[a];
        }
        if (LBM_E[a].x != 0.0) {
            return LBM_MIRROR_X[a];
        }
        return LBM_MIRROR_Y[a];
    }
    return LBM_OPP[a];
}

fn lbm_source(region: u32, cell: u32, a: u32) -> i32 {
    let sx = i32(cell % lbm_sim.width) - i32(LBM_E[a].x);
    let sy = i32(cell / lbm_sim.width) - i32(LBM_E[a].y);
    if (sx < 0 || sy < 0 || u32(sx) >= lbm_sim.width || u32(sy) >= lbm_sim.height) {
        return -1;
    }
    let s = lbm_cell(u32(sx), u32(sy));
    if (lbm_is_solid(s)) {
        return -1;
    }
    return i32(s);
}

@compute @workgroup_size(8, 8)
fn lbm_feq(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lbm_sim.width || gid.y >= lbm_sim.height) {
        return;
    }
    let cell = lbm_cell(gid.x, gid.y);
    if (lbm_is_solid(cell) || lbm_depth[cell] <= 0.0) {
        lbm_zero(LBM_REGION_EQ, cell);
        return;
    }
    let u = lbm_velocity[cell];
    let eq = lbm_equilibrium(lbm_depth[cell], u.x, u.y);
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        lbm_set(LBM_REGION_EQ, cell, a, eq[a]);
    }
}

@compute @workgroup_size(8, 8)
fn lbm_stream(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lbm_sim.width || gid.y >= lbm_sim.height) {
        return;
    }
    let cell = lbm_cell(gid.x, gid.y);
    let read = lbm_read_region();
    let write = lbm_write_region();
    if (lbm_is_solid(cell) || lbm_is_dry(cell)) {
        lbm_zero(write, cell);
        return;
    }
    var out: array<f32, 9>;
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        let s = lbm_source(read, cell, a);
        if (s >= 0) {
            out[a] = out[a] + lbm_relax(read, u32(s), a, lbm_force(u32(s)));
        }
    }
    let own = lbm_force(cell);
    for (var b: u32 = 0u; b < 9u; b = b + 1u) {
        if (lbm_blocked(cell, b)) {
            let r = lbm_reflect(cell, b);
            out[r] = out[r] + lbm_relax(read, cell, b, own);
        }
    }
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        lbm_set(write, cell, a, out[a]);
    }
}

fn lbm_zou_he(
    region: u32,
    cell: u32,
    rho: f32,
    ux: f32,
    uy: f32,
    unknowns: array<u32, 3>,
) {
    let eq = lbm_equilibrium(rho, ux, uy);
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        let a = unknowns[i];
        let opposite = LBM_OPP[a];
        let value = lbm_get(region, cell, opposite) + eq[a] - eq[opposite];
        lbm_set(region, cell, a, value);
    }
}

@compute @workgroup_size(8, 8)
fn lbm_boundaries(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lbm_sim.width || gid.y >= lbm_sim.height) {
        return;
    }
    let x = gid.x;
    let y = gid.y;
    let cell = lbm_cell(x, y);
    let kind = lbm_boundary[cell];
    if (kind != LBM_BOUNDARY_INFLOW && kind != LBM_BOUNDARY_OUTFLOW) {
        return;
    }
    let write = lbm_write_region();
    var f: array<f32, 9>;
    for (var a: u32 = 0u; a < 9u; a = a + 1u) {
        f[a] = lbm_get(write, cell, a);
    }
    let c = lbm_sim.lattice_speed;
    let west = x == 0u;
    let east = x + 1u == lbm_sim.width;
    let south = y == 0u;
    let north = y + 1u == lbm_sim.height;
    if (kind == LBM_BOUNDARY_INFLOW) {
        let ux = lbm_sim.inflow_x;
        let uy = lbm_sim.inflow_y;
        if (west) {
            let rho =
                (f[0] + f[3] + f[7] + 2.0 * (f[4] + f[5] + f[6])) / max(1.0 - ux / c, 1.0e-3);
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(1u, 2u, 8u));
        }
        if (east) {
            let rho =
                (f[0] + f[3] + f[7] + 2.0 * (f[1] + f[2] + f[8])) / max(1.0 + ux / c, 1.0e-3);
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(5u, 4u, 6u));
        }
        if (south) {
            let rho =
                (f[0] + f[1] + f[5] + 2.0 * (f[6] + f[7] + f[8])) / max(1.0 - uy / c, 1.0e-3);
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(2u, 3u, 4u));
        }
        if (north) {
            let rho =
                (f[0] + f[1] + f[5] + 2.0 * (f[2] + f[3] + f[4])) / max(1.0 + uy / c, 1.0e-3);
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(6u, 7u, 8u));
        }
    } else {
        let rho = max(lbm_sim.outflow_depth, 1.0e-3);
        if (west) {
            let ux = c * (1.0 - (f[0] + f[3] + f[7] + 2.0 * (f[4] + f[5] + f[6])) / rho);
            let uy = c * (2.0 * (f[4] - f[6]) + f[3] - f[7]) / (rho * max(1.0 - ux / c, 1.0e-3));
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(1u, 2u, 8u));
        }
        if (east) {
            let ux = c * ((f[0] + f[3] + f[7] + 2.0 * (f[1] + f[2] + f[8])) / rho - 1.0);
            let uy = c * (2.0 * (f[2] - f[8]) + f[3] - f[7]) / (rho * max(1.0 + ux / c, 1.0e-3));
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(5u, 4u, 6u));
        }
        if (south) {
            let uy = c * (1.0 - (f[0] + f[1] + f[5] + 2.0 * (f[6] + f[7] + f[8])) / rho);
            let ux = c * (2.0 * (f[6] - f[8]) + f[1] - f[5]) / (rho * max(1.0 - uy / c, 1.0e-3));
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(2u, 3u, 4u));
        }
        if (north) {
            let uy = c * ((f[0] + f[1] + f[5] + 2.0 * (f[2] + f[3] + f[4])) / rho - 1.0);
            let ux = c * (2.0 * (f[2] - f[4]) + f[1] - f[5]) / (rho * max(1.0 + uy / c, 1.0e-3));
            lbm_zou_he(write, cell, rho, ux, uy, array<u32, 3>(6u, 7u, 8u));
        }
    }
}

@compute @workgroup_size(8, 8)
fn lbm_macro(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= lbm_sim.width || gid.y >= lbm_sim.height) {
        return;
    }
    let cell = lbm_cell(gid.x, gid.y);
    let write = lbm_write_region();
    if (lbm_is_solid(cell)) {
        lbm_depth[cell] = 0.0;
        lbm_velocity[cell] = vec2<f32>(0.0, 0.0);
        lbm_zero(write, cell);
        return;
    }
    let m = lbm_moment(write, cell);
    if (!(m.x > 0.0)) {
        lbm_depth[cell] = 0.0;
        lbm_velocity[cell] = vec2<f32>(0.0, 0.0);
        lbm_zero(write, cell);
        return;
    }
    let clamped = lbm_clamp(m.x, m.y, m.z);
    if (clamped.x != m.y || clamped.y != m.z) {
        let before = lbm_equilibrium(m.x, m.y, m.z);
        let after = lbm_equilibrium(m.x, clamped.x, clamped.y);
        for (var a: u32 = 0u; a < 9u; a = a + 1u) {
            let value = lbm_get(write, cell, a) + after[a] - before[a];
            lbm_set(write, cell, a, value);
        }
    }
    lbm_depth[cell] = m.x;
    lbm_velocity[cell] = clamped;
}
