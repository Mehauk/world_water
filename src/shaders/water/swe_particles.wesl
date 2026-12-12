struct SweParticleSim {
    gravity: f32,
    drag: f32,
    particle_volume: f32,
    step_height: f32,
    texel: f32,
    time_step: f32,
    width: u32,
    height: u32,
    max_particles: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const SWE_WALL_EPSILON: f32 = 1.0e-3;
const SWE_WALL_X: u32 = 1u;
const SWE_WALL_Y: u32 = 2u;
const SWE_FIXED_SCALE: f32 = 4096.0;
const SWE_ARG_ALIVE: u32 = 0u;
const SWE_ARG_KEPT: u32 = 1u;
const SWE_ARG_DISPATCH: u32 = 2u;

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
    let flux = face_velocity * sim.time_step * sim.texel * up_depth;
    return min(flux, up_depth * sim.texel * sim.texel);
}

fn swe_spawn_run(base: u32, count: u32, origin: vec3<f32>, drift: vec3<f32>) {
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        swe_pos[base + k] = vec4<f32>(origin, 1.0);
        swe_vel[base + k] = vec4<f32>(drift, 0.0);
    }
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
        let drops = up_terrain > textureLoad(swe_terrain, east, 0).x + sim.step_height;
        var wf = 0u;
        if (swe_walls[face] & SWE_WALL_X) == 0u && drops && up_depth > SWE_WALL_EPSILON && u > 0.0 {
            let flux = swe_face_flux(up_depth, u);
            let count = u32((swe_debt[face] + flux) / sim.particle_volume);
            let base = atomicAdd(&swe_args[SWE_ARG_ALIVE], count);
            if (base + count <= sim.max_particles) {
                wf = 1u;
                drain = drain + flux / (sim.texel * sim.texel);
                swe_debt[face] = swe_debt[face] + flux - f32(count) * sim.particle_volume;
                let surface = up_terrain + up_depth - flux / (sim.texel * sim.texel);
                swe_spawn_run(base, count, vec3<f32>(f32(gid.x + 1u) * sim.texel, f32(gid.y) * sim.texel, surface), vec3<f32>(u, 0.0, 0.0));
            } else {
                atomicSub(&swe_args[SWE_ARG_ALIVE], count);
            }
        }
        swe_wf_x[face] = wf;
    }
    if (gid.y + 1u < sim.height) {
        let face = cell + sim.width;
        let north = vec2<i32>(gx, gy + 1);
        let v = textureLoad(swe_velocity, north, 0).y;
        let drops = up_terrain > textureLoad(swe_terrain, north, 0).x + sim.step_height;
        var wf = 0u;
        if (swe_walls[face] & SWE_WALL_Y) == 0u && drops && up_depth > SWE_WALL_EPSILON && v > 0.0 {
            let flux = swe_face_flux(up_depth, v);
            let debt = cells + face;
            let count = u32((swe_debt[debt] + flux) / sim.particle_volume);
            let base = atomicAdd(&swe_args[SWE_ARG_ALIVE], count);
            if (base + count <= sim.max_particles) {
                wf = 1u;
                drain = drain + flux / (sim.texel * sim.texel);
                swe_debt[debt] = swe_debt[debt] + flux - f32(count) * sim.particle_volume;
                let surface = up_terrain + up_depth - flux / (sim.texel * sim.texel);
                swe_spawn_run(base, count, vec3<f32>(f32(gid.x) * sim.texel, f32(gid.y + 1u) * sim.texel, surface), vec3<f32>(0.0, v, 0.0));
            } else {
                atomicSub(&swe_args[SWE_ARG_ALIVE], count);
            }
        }
        swe_wf_y[face] = wf;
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
    v = (v + vec3<f32>(0.0, 0.0, -sim.gravity * sim.time_step)) / (1.0 + coefficient * sim.time_step);
    p = vec4<f32>(p.xyz + v * sim.time_step, p.w);
    let cx = clamp(i32(floor(p.x / sim.texel)), 0, i32(sim.width) - 1);
    let cy = clamp(i32(floor(p.y / sim.texel)), 0, i32(sim.height) - 1);
    let cell = u32(cy) * sim.width + u32(cx);
    let coord = vec2<i32>(cx, cy);
    let surface = textureLoad(swe_depth, coord, 0).x + textureLoad(swe_terrain, coord, 0).x;
    if (p.z <= surface) {
        p = vec4<f32>(p.xy, surface, -1.0);
        atomicAdd(&swe_pool_u[cell], i32(v.x * sim.particle_volume * SWE_FIXED_SCALE));
        atomicAdd(&swe_pool_v[cell], i32(v.y * sim.particle_volume * SWE_FIXED_SCALE));
        atomicAdd(&swe_pool_h[cell], i32(sim.particle_volume * SWE_FIXED_SCALE));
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

@compute @workgroup_size(1)
fn swe_particles_indirect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let alive = atomicLoad(&swe_args[SWE_ARG_ALIVE]);
    atomicStore(&swe_args[SWE_ARG_DISPATCH], (alive + 63u) / 64u);
    atomicStore(&swe_args[SWE_ARG_DISPATCH + 1u], 1u);
    atomicStore(&swe_args[SWE_ARG_DISPATCH + 2u], 1u);
}
