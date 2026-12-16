import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_r};

struct SurfaceWaveSim {
    alpha: f32,
    beta: f32,
    damping: f32,
    size: u32,
    toroidal: u32,
    sponge: f32,
    offset_x: i32,
    offset_y: i32,
    advance_x: i32,
    advance_y: i32,
    texel: f32,
    water_height: f32,
    sponge_damp: f32,
    obstacle_count: u32,
}

@group(0) @binding(0)
var<uniform> sw_sim: SurfaceWaveSim;

@group(0) @binding(1)
var sw_prev: texture_2d<f32>;

@group(0) @binding(2)
var sw_older: texture_2d<f32>;

@group(0) @binding(3)
var sw_boundary: texture_2d<f32>;

@group(0) @binding(4)
var sw_next: texture_storage_2d<r32float, write>;

@group(0) @binding(5)
var sw_impulse: texture_2d<f32>;

@group(0) @binding(6)
var sw_prev_rw: texture_storage_2d<r32float, read_write>;

@group(0) @binding(7)
var sw_older_rw: texture_storage_2d<r32float, write>;

@group(0) @binding(8)
var sw_terrain: texture_2d<f32>;

@group(0) @binding(9)
var<uniform> sw_terrain_field: WorldField;

@group(0) @binding(10)
var<uniform> sw_obstacles: array<vec4<f32>, 16>;

@group(0) @binding(11)
var sw_boundary_rw: texture_storage_2d<r32float, write>;

fn sw_wrap(cell: vec2<i32>) -> vec2<i32> {
    let size = i32(sw_sim.size);
    return vec2<i32>(
        ((cell.x % size) + size) % size,
        ((cell.y % size) + size) % size,
    );
}

fn sw_sim_index(cell: vec2<i32>) -> vec2<i32> {
    if (sw_sim.toroidal == 1u) {
        return sw_wrap(cell + vec2<i32>(sw_sim.offset_x, sw_sim.offset_y));
    }
    return cell;
}

fn sw_inside(cell: vec2<i32>) -> bool {
    let size = i32(sw_sim.size);
    return cell.x >= 0 && cell.y >= 0 && cell.x < size && cell.y < size;
}

fn sw_neighbour(sim_cell: vec2<i32>, here_value: f32) -> f32 {
    var cell = sim_cell;
    if (sw_sim.toroidal == 1u) {
        cell = sw_wrap(sim_cell);
    } else if (!sw_inside(sim_cell)) {
        return here_value;
    }
    if (textureLoad(sw_boundary, cell, 0).x > 0.0) {
        return here_value;
    }
    return textureLoad(sw_prev, cell, 0).x;
}

@compute @workgroup_size(8, 8)
fn surface_wave_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sw_sim.size || gid.y >= sw_sim.size) {
        return;
    }
    let here = sw_sim_index(vec2<i32>(i32(gid.x), i32(gid.y)));
    if (textureLoad(sw_boundary, here, 0).x > 0.0) {
        textureStore(sw_next, here, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let held = textureLoad(sw_prev, here, 0).x;
    let sum = sw_neighbour(vec2<i32>(here.x + 1, here.y), held)
        + sw_neighbour(vec2<i32>(here.x - 1, here.y), held)
        + sw_neighbour(vec2<i32>(here.x, here.y + 1), held)
        + sw_neighbour(vec2<i32>(here.x, here.y - 1), held);
    let older = textureLoad(sw_older, here, 0).x;
    let size = f32(sw_sim.size);
    let edge = min(
        min(f32(gid.x), size - 1.0 - f32(gid.x)),
        min(f32(gid.y), size - 1.0 - f32(gid.y)),
    );
    let sponge = mix(sw_sim.sponge_damp, 1.0, smoothstep(0.0, max(sw_sim.sponge, 1.0), edge));
    let next = sponge * sw_sim.damping * (held + sw_sim.beta * (held - older) + sw_sim.alpha * (sum - 4.0 * held));
    textureStore(sw_next, here, vec4<f32>(next, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn surface_wave_boundary(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sw_sim.size || gid.y >= sw_sim.size) {
        return;
    }
    let here = sw_sim_index(vec2<i32>(i32(gid.x), i32(gid.y)));
    var blocked: f32 = 0.0;
    if (sw_terrain_field.inv_size.x > 0.0) {
        let world = (vec2<f32>(
            f32(gid.x) + f32(sw_sim.offset_x),
            f32(gid.y) + f32(sw_sim.offset_y),
        ) + vec2<f32>(0.5)) * sw_sim.texel;
        if (field2d_sample_r(sw_terrain, sw_terrain_field, world) > sw_sim.water_height) {
            blocked = 1.0;
        }
        let discs = min(sw_sim.obstacle_count, 16u);
        for (var i: u32 = 0u; i < discs; i = i + 1u) {
            let disc = sw_obstacles[i];
            if (length(world - disc.xy) < disc.z) {
                blocked = 1.0;
            }
        }
    }
    textureStore(sw_boundary_rw, here, vec4<f32>(blocked, 0.0, 0.0, 0.0));
}

fn sw_in_strip(line: i32, start: i32, strips: i32) -> bool {
    let size = i32(sw_sim.size);
    let d = ((line - start) % size + size) % size;
    return d < strips;
}

@compute @workgroup_size(8, 8)
fn surface_wave_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sw_sim.size || gid.y >= sw_sim.size) {
        return;
    }
    if (sw_sim.toroidal != 1u) {
        return;
    }
    let size = i32(sw_sim.size);
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let strips_x = min(abs(sw_sim.advance_x), size);
    let start_x = select(sw_sim.offset_x, sw_sim.offset_x - sw_sim.advance_x, sw_sim.advance_x > 0);
    let strips_y = min(abs(sw_sim.advance_y), size);
    let start_y = select(sw_sim.offset_y, sw_sim.offset_y - sw_sim.advance_y, sw_sim.advance_y > 0);
    if (!sw_in_strip(cell.x, start_x, strips_x) && !sw_in_strip(cell.y, start_y, strips_y)) {
        return;
    }
    textureStore(sw_prev_rw, cell, vec4<f32>(0.0, 0.0, 0.0, 0.0));
    textureStore(sw_older_rw, cell, vec4<f32>(0.0, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn surface_wave_stamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= sw_sim.size || gid.y >= sw_sim.size) {
        return;
    }
    let here = sw_sim_index(vec2<i32>(i32(gid.x), i32(gid.y)));
    if (textureLoad(sw_boundary, here, 0).x > 0.0) {
        return;
    }
    let impulse = textureLoad(sw_impulse, here, 0).x;
    let held = textureLoad(sw_prev_rw, here).x;
    textureStore(sw_prev_rw, here, vec4<f32>(held + impulse, 0.0, 0.0, 0.0));
}
