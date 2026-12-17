struct SweParticleSim {
    gravity: f32,
    drag: f32,
    particle_volume: f32,
    step_height: f32,
    texel: f32,
    time_step: f32,
    origin: vec2<f32>,
    width: u32,
    height: u32,
    max_particles: u32,
    pad0: u32,
}

const SWE_WALL_EPSILON: f32 = 1.0e-3;
const SWE_WALL_X: u32 = 1u;
const SWE_WALL_Y: u32 = 2u;
const SWE_FIXED_SCALE: f32 = 65536.0;
const SWE_ARG_ALIVE: u32 = 0u;
const SWE_ARG_KEPT: u32 = 1u;
const SWE_ARG_DISPATCH: u32 = 2u;
const SWE_ARG_DRAW: u32 = 5u;
const SWE_SPRAY_INDICES: u32 = 6u;
const SWE_ARG_LIVE_DISPATCH: u32 = 10u;
const SWE_ARG_KEPT_DISPATCH: u32 = 13u;

@group(0) @binding(0)
var<uniform> sim: SweParticleSim;

@group(0) @binding(1)
var swe_depth: texture_2d<f32>;

@group(0) @binding(2)
var swe_terrain: texture_2d<f32>;

@group(0) @binding(3)
var swe_velocity: texture_2d<f32>;

@group(0) @binding(4)
var<storage, read> swe_walls: array<u32>;

@group(0) @binding(5)
var<storage, read_write> swe_wf_x: array<u32>;

@group(0) @binding(6)
var<storage, read_write> swe_wf_y: array<u32>;

@group(0) @binding(7)
var<storage, read_write> swe_debt: array<f32>;

@group(0) @binding(8)
var<storage, read_write> swe_args: array<atomic<u32>>;

@group(0) @binding(9)
var<storage, read_write> swe_pos: array<vec4<f32>>;

@group(0) @binding(10)
var<storage, read_write> swe_vel: array<vec4<f32>>;

@group(0) @binding(11)
var<storage, read_write> swe_pos_next: array<vec4<f32>>;

@group(0) @binding(12)
var<storage, read_write> swe_vel_next: array<vec4<f32>>;

@group(0) @binding(13)
var<storage, read_write> swe_pool_u: array<atomic<i32>>;

@group(0) @binding(14)
var<storage, read_write> swe_pool_v: array<atomic<i32>>;

@group(0) @binding(15)
var<storage, read_write> swe_pool_h: array<atomic<i32>>;

@group(0) @binding(16)
var swe_depth_out: texture_storage_2d<r32float, write>;

@group(0) @binding(17)
var swe_velocity_out: texture_storage_2d<rg32float, write>;

fn swe_face_flux(up_depth: f32, face_velocity: f32) -> f32 {
    let flux = abs(face_velocity) * sim.time_step * sim.texel * up_depth;
    return min(flux, up_depth * sim.texel * sim.texel);
}

fn swe_spawn_run(base: u32, count: u32, origin: vec3<f32>, drift: vec3<f32>) {
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        swe_pos[base + k] = vec4<f32>(origin, 1.0);
        swe_vel[base + k] = vec4<f32>(drift, 0.0);
    }
}

fn swe_waterfall(
    face: u32,
    debt: u32,
    blocked: bool,
    u: f32,
    up_depth: f32,
    drain: f32,
    up_terrain: f32,
    down_terrain: f32,
    origin: vec2<f32>,
    drift: vec3<f32>,
) -> vec2<f32> {
    let available = max(up_depth - drain, 0.0);
    let drops = up_terrain > down_terrain + sim.step_height;
    if (blocked || !(drops && available > SWE_WALL_EPSILON && u != 0.0)) {
        return vec2<f32>(0.0, 0.0);
    }
    let flux = swe_face_flux(available, u);
    let count = u32((swe_debt[debt] + flux) / sim.particle_volume);
    let base = atomicAdd(&swe_args[SWE_ARG_ALIVE], count);
    if (base + count > sim.max_particles) {
        atomicSub(&swe_args[SWE_ARG_ALIVE], count);
        return vec2<f32>(0.0, 0.0);
    }
    swe_debt[debt] = swe_debt[debt] + flux - f32(count) * sim.particle_volume;
    let surface = up_terrain + available - flux / (sim.texel * sim.texel);
    swe_spawn_run(base, count, vec3<f32>(sim.origin.x + origin.x, surface, sim.origin.y + origin.y), drift);
    return vec2<f32>(flux / (sim.texel * sim.texel), 1.0);
}

@compute @workgroup_size(8, 8)
fn swe_particles_create(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sim.width || gid.y >= sim.height) {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let cell = gid.y * sim.width + gid.x;
    let cells = sim.width * sim.height;
    let here = vec2<i32>(gx, gy);
    let up_depth = textureLoad(swe_depth, here, 0).x;
    let up_terrain = textureLoad(swe_terrain, here, 0).x;
    var drain = 0.0;
    if (gid.x + 1u < sim.width) {
        let face = cell + 1u;
        let east = vec2<i32>(gx + 1, gy);
        let u = textureLoad(swe_velocity, east, 0).x;
        if (u >= 0.0) {
            let blocked = (swe_walls[face] & SWE_WALL_X) != 0u;
            let down = textureLoad(swe_terrain, east, 0).x;
            let origin = vec2<f32>(f32(gid.x + 1u) * sim.texel, f32(gid.y) * sim.texel);
            let result = swe_waterfall(face, face, blocked, u, up_depth, drain, up_terrain, down, origin, vec3<f32>(u, 0.0, 0.0));
            drain = drain + result.x;
            swe_wf_x[face] = u32(result.y);
        }
    }
    if (gid.x > 0u) {
        let face = cell;
        let u = textureLoad(swe_velocity, here, 0).x;
        if (u < 0.0) {
            let blocked = (swe_walls[face] & SWE_WALL_X) != 0u;
            let west = vec2<i32>(gx - 1, gy);
            let down = textureLoad(swe_terrain, west, 0).x;
            let origin = vec2<f32>(f32(gid.x) * sim.texel, f32(gid.y) * sim.texel);
            let result = swe_waterfall(face, face, blocked, u, up_depth, drain, up_terrain, down, origin, vec3<f32>(u, 0.0, 0.0));
            drain = drain + result.x;
            swe_wf_x[face] = u32(result.y);
        }
    }
    if (gid.y + 1u < sim.height) {
        let face = cell + sim.width;
        let debt = cells + face;
        let north = vec2<i32>(gx, gy + 1);
        let v = textureLoad(swe_velocity, north, 0).y;
        if (v >= 0.0) {
            let blocked = (swe_walls[face] & SWE_WALL_Y) != 0u;
            let down = textureLoad(swe_terrain, north, 0).x;
            let origin = vec2<f32>(f32(gid.x) * sim.texel, f32(gid.y + 1u) * sim.texel);
            let result = swe_waterfall(face, debt, blocked, v, up_depth, drain, up_terrain, down, origin, vec3<f32>(0.0, 0.0, v));
            drain = drain + result.x;
            swe_wf_y[face] = u32(result.y);
        }
    }
    if (gid.y > 0u) {
        let face = cell;
        let debt = cells + face;
        let v = textureLoad(swe_velocity, here, 0).y;
        if (v < 0.0) {
            let blocked = (swe_walls[face] & SWE_WALL_Y) != 0u;
            let south = vec2<i32>(gx, gy - 1);
            let down = textureLoad(swe_terrain, south, 0).x;
            let origin = vec2<f32>(f32(gid.x) * sim.texel, f32(gid.y) * sim.texel);
            let result = swe_waterfall(face, debt, blocked, v, up_depth, drain, up_terrain, down, origin, vec3<f32>(0.0, 0.0, v));
            drain = drain + result.x;
            swe_wf_y[face] = u32(result.y);
        }
    }
    textureStore(swe_depth_out, here, vec4<f32>(max(up_depth - drain, 0.0), 0.0, 0.0, 0.0));
}

@compute @workgroup_size(64)
fn swe_particles_advance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= atomicLoad(&swe_args[SWE_ARG_ALIVE])) {
        return;
    }
    var p = swe_pos[slot];
    if (p.w <= 0.0) {
        return;
    }
    var v = swe_vel[slot].xyz;
    let coefficient = sim.drag * length(v);
    v = (v + vec3<f32>(0.0, -sim.gravity * sim.time_step, 0.0)) / (1.0 + coefficient * sim.time_step);
    p = vec4<f32>(p.xyz + v * sim.time_step, p.w);
    let cx = clamp(i32(floor((p.x - sim.origin.x) / sim.texel)), 0, i32(sim.width) - 1);
    let cy = clamp(i32(floor((p.z - sim.origin.y) / sim.texel)), 0, i32(sim.height) - 1);
    let cell = u32(cy) * sim.width + u32(cx);
    let coord = vec2<i32>(cx, cy);
    let surface = textureLoad(swe_depth, coord, 0).x + textureLoad(swe_terrain, coord, 0).x;
    if (p.y <= surface) {
        p = vec4<f32>(p.x, surface, p.z, -1.0);
        atomicAdd(&swe_pool_u[cell], i32(round(v.x * sim.particle_volume * SWE_FIXED_SCALE)));
        atomicAdd(&swe_pool_v[cell], i32(round(v.z * sim.particle_volume * SWE_FIXED_SCALE)));
        atomicAdd(&swe_pool_h[cell], i32(round(sim.particle_volume * SWE_FIXED_SCALE)));
    }
    swe_pos[slot] = p;
    swe_vel[slot] = vec4<f32>(v, 0.0);
}

@compute @workgroup_size(8, 8)
fn swe_particles_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sim.width || gid.y >= sim.height) {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let cell = gid.y * sim.width + gid.x;
    let here = vec2<i32>(gx, gy);
    let deposits = atomicLoad(&swe_pool_h[cell]);
    let momentum_x = atomicLoad(&swe_pool_u[cell]);
    let momentum_y = atomicLoad(&swe_pool_v[cell]);
    atomicStore(&swe_pool_h[cell], 0);
    atomicStore(&swe_pool_u[cell], 0);
    atomicStore(&swe_pool_v[cell], 0);
    var depth = textureLoad(swe_depth, here, 0).x;
    var flow = textureLoad(swe_velocity, here, 0).xy;
    if (deposits != 0) {
        let pool_h = f32(deposits) / SWE_FIXED_SCALE;
        let pool_u = f32(momentum_x) / SWE_FIXED_SCALE;
        let pool_v = f32(momentum_y) / SWE_FIXED_SCALE;
        let area = sim.texel * sim.texel;
        let mass = depth * area + pool_h;
        flow = vec2<f32>(
            (flow.x * depth * area + pool_u) / mass,
            (flow.y * depth * area + pool_v) / mass,
        );
        depth = depth + pool_h / area;
    }
    textureStore(swe_depth_out, here, vec4<f32>(depth, 0.0, 0.0, 0.0));
    textureStore(swe_velocity_out, here, vec4<f32>(flow, 0.0, 0.0));
}

@compute @workgroup_size(64)
fn swe_particles_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= atomicLoad(&swe_args[SWE_ARG_ALIVE])) {
        return;
    }
    let p = swe_pos[slot];
    if (p.w <= 0.0) {
        return;
    }
    let kept = atomicAdd(&swe_args[SWE_ARG_KEPT], 1u);
    swe_pos_next[kept] = p;
    swe_vel_next[kept] = swe_vel[slot];
}

@compute @workgroup_size(64)
fn swe_particles_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= atomicLoad(&swe_args[SWE_ARG_KEPT])) {
        return;
    }
    swe_pos[slot] = swe_pos_next[slot];
    swe_vel[slot] = swe_vel_next[slot];
}

@compute @workgroup_size(1)
fn swe_particles_fold(@builtin(global_invocation_id) gid: vec3<u32>) {
    let kept = atomicLoad(&swe_args[SWE_ARG_KEPT]);
    atomicStore(&swe_args[SWE_ARG_ALIVE], kept);
    atomicStore(&swe_args[SWE_ARG_KEPT], 0u);
}

@compute @workgroup_size(1)
fn swe_particles_dispatch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let live = atomicLoad(&swe_args[SWE_ARG_ALIVE]);
    atomicStore(&swe_args[SWE_ARG_LIVE_DISPATCH], (live + 63u) / 64u);
    atomicStore(&swe_args[SWE_ARG_LIVE_DISPATCH + 1u], 1u);
    atomicStore(&swe_args[SWE_ARG_LIVE_DISPATCH + 2u], 1u);
}

@compute @workgroup_size(1)
fn swe_particles_compacted(@builtin(global_invocation_id) gid: vec3<u32>) {
    let kept = atomicLoad(&swe_args[SWE_ARG_KEPT]);
    atomicStore(&swe_args[SWE_ARG_KEPT_DISPATCH], (kept + 63u) / 64u);
    atomicStore(&swe_args[SWE_ARG_KEPT_DISPATCH + 1u], 1u);
    atomicStore(&swe_args[SWE_ARG_KEPT_DISPATCH + 2u], 1u);
}

@compute @workgroup_size(1)
fn swe_particles_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let alive = atomicLoad(&swe_args[SWE_ARG_ALIVE]);
    atomicStore(&swe_args[SWE_ARG_DISPATCH], (alive + 63u) / 64u);
    atomicStore(&swe_args[SWE_ARG_DISPATCH + 1u], 1u);
    atomicStore(&swe_args[SWE_ARG_DISPATCH + 2u], 1u);
    atomicStore(&swe_args[SWE_ARG_DRAW], SWE_SPRAY_INDICES);
    atomicStore(&swe_args[SWE_ARG_DRAW + 1u], alive);
    atomicStore(&swe_args[SWE_ARG_DRAW + 2u], 0u);
    atomicStore(&swe_args[SWE_ARG_DRAW + 3u], 0u);
    atomicStore(&swe_args[SWE_ARG_DRAW + 4u], 0u);
}
