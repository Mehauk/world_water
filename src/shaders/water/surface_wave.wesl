struct SurfaceWaveSim {
    alpha: f32,
    beta: f32,
    damping: f32,
    size: u32,
    toroidal: u32,
    pad0: u32,
    offset_x: i32,
    offset_y: i32,
    advance_x: i32,
    advance_y: i32,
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
var sw_prev_rw: texture_storage_2d<r32float, write>;

@group(0) @binding(7)
var sw_older_rw: texture_storage_2d<r32float, write>;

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
    let next = sw_sim.damping * (held + sw_sim.beta * (held - older) + sw_sim.alpha * (sum - 4.0 * held));
    textureStore(sw_next, here, vec4<f32>(next, 0.0, 0.0, 0.0));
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
    let held = textureLoad(sw_prev, here, 0).x;
    textureStore(sw_prev_rw, here, vec4<f32>(held + impulse, 0.0, 0.0, 0.0));
}
