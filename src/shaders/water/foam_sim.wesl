import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_rg, field2d_sample_rgba};
import package::shaders::water::obstacle_math::{deflect_flow, rock_break_foam, rock_wake_foam};
import package::shaders::water::swell_types::{SwellSet, swell_height};

const FOAM_SIM_RIVER_FLOOR: f32 = 1.2;
const FOAM_SIM_RIVER_CEIL: f32 = 3.0;
const FOAM_SIM_RIVER_GRADE_FLOOR: f32 = 0.12;
const FOAM_SIM_RIVER_GRADE_CEIL: f32 = 0.45;
const FOAM_SIM_CHUTE_FLOOR: f32 = 0.15;
const FOAM_SIM_CHUTE_CEIL: f32 = 0.6;
const FOAM_SIM_CHUTE_FLOW_FLOOR: f32 = 0.6;
const FOAM_SIM_CHUTE_FLOW_CEIL: f32 = 1.6;
const FOAM_SIM_AERATION: f32 = 0.5;
const FOAM_SIM_DRIFT: vec2<f32> = vec2<f32>(0.05, -0.035);

struct FoamSim {
    bounds_min: vec2<f32>,
    size: u32,
    waterline: f32,
    offset_x: i32,
    offset_y: i32,
    advance_x: i32,
    advance_y: i32,
    texel: f32,
    dt: f32,
    decay: f32,
    aeration_decay: f32,
    diffuse: f32,
    river_gain: f32,
    time: f32,
    edge_len: f32,
    rocks: f32,
}

@group(0) @binding(0)
var<uniform> foam_sim: FoamSim;

@group(0) @binding(1)
var<uniform> foam_swells: SwellSet;

@group(0) @binding(2)
var<uniform> foam_flow_field: WorldField;

@group(0) @binding(3)
var foam_flow_map: texture_2d<f32>;

@group(0) @binding(4)
var foam_prev: texture_2d<f32>;

@group(0) @binding(5)
var foam_next: texture_storage_2d<rg16float, write>;

@group(0) @binding(6)
var foam_rw: texture_storage_2d<rg16float, write>;

@group(0) @binding(7)
var<uniform> foam_obstacle_field: WorldField;

@group(0) @binding(8)
var foam_obstacle_map: texture_2d<f32>;

const FOAM_SIM_ROCK_GAIN: f32 = 0.8;

fn foam_obstacle_at(world_xz: vec2<f32>) -> vec4<f32> {
    if (foam_sim.rocks < 0.5) {
        return vec4<f32>(1.0e5, 1.0, 0.0, 0.0);
    }
    return field2d_sample_rgba(foam_obstacle_map, foam_obstacle_field, world_xz);
}

fn foam_wrap(cell: vec2<i32>) -> vec2<i32> {
    let size = i32(foam_sim.size);
    return vec2<i32>(
        ((cell.x % size) + size) % size,
        ((cell.y % size) + size) % size,
    );
}

fn foam_texel(cell: vec2<i32>) -> vec2<f32> {
    return foam_sim.bounds_min + (vec2<f32>(cell) + vec2<f32>(0.5)) * foam_sim.texel;
}

fn foam_at_logical(cell: vec2<i32>) -> vec2<f32> {
    let size = i32(foam_sim.size);
    if (cell.x < 0 || cell.y < 0 || cell.x >= size || cell.y >= size) {
        return vec2<f32>(0.0);
    }
    return textureLoad(
        foam_prev,
        foam_wrap(cell + vec2<i32>(foam_sim.offset_x, foam_sim.offset_y)),
        0,
    ).rg;
}

fn foam_sample(world_xz: vec2<f32>) -> vec2<f32> {
    let pos = (world_xz - foam_sim.bounds_min) / foam_sim.texel - vec2<f32>(0.5);
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let fx = pos.x - f32(x0);
    let fy = pos.y - f32(y0);
    let near = mix(
        foam_at_logical(vec2<i32>(x0, y0)),
        foam_at_logical(vec2<i32>(x0 + 1, y0)),
        fx,
    );
    let far = mix(
        foam_at_logical(vec2<i32>(x0, y0 + 1)),
        foam_at_logical(vec2<i32>(x0 + 1, y0 + 1)),
        fx,
    );
    return mix(near, far, fy);
}

fn foam_velocity(world_xz: vec2<f32>) -> vec2<f32> {
    return field2d_sample_rg(foam_flow_map, foam_flow_field, world_xz) + FOAM_SIM_DRIFT;
}

fn foam_surface_at(world_xz: vec2<f32>) -> f32 {
    return foam_sim.waterline + swell_height(foam_swells, world_xz, foam_sim.time, foam_sim.edge_len);
}

fn foam_river_source(world_xz: vec2<f32>, velocity: vec2<f32>) -> f32 {
    let flow = field2d_sample_rgba(foam_flow_map, foam_flow_field, world_xz);
    let speed = length(velocity);
    let breaking = smoothstep(FOAM_SIM_RIVER_GRADE_FLOOR, FOAM_SIM_RIVER_GRADE_CEIL, flow.a);
    let rapid = smoothstep(FOAM_SIM_RIVER_FLOOR, FOAM_SIM_RIVER_CEIL, speed) * breaking;
    let falling = smoothstep(FOAM_SIM_CHUTE_FLOW_FLOOR, FOAM_SIM_CHUTE_FLOW_CEIL, speed);
    let chute = smoothstep(FOAM_SIM_CHUTE_FLOOR, FOAM_SIM_CHUTE_CEIL, flow.a) * falling;
    return clamp(max(rapid, chute), 0.0, 1.0);
}

fn foam_in_strip(line: i32, start: i32, strips: i32) -> bool {
    let size = i32(foam_sim.size);
    let d = ((line - start) % size + size) % size;
    return d < strips;
}

@compute @workgroup_size(8, 8)
fn foam_advect_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_sim.size || gid.y >= foam_sim.size) {
        return;
    }
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let here = foam_wrap(cell + vec2<i32>(foam_sim.offset_x, foam_sim.offset_y));
    let world = foam_texel(cell);
    let raw_velocity = foam_velocity(world);
    let obs = foam_obstacle_at(world);
    let velocity = deflect_flow(raw_velocity, obs);
    let trail = velocity * foam_sim.dt;
    let held = foam_sample(world - trail);
    let spread = mix(
        held,
        (foam_at_logical(cell + vec2<i32>(1, 0))
            + foam_at_logical(cell + vec2<i32>(-1, 0))
            + foam_at_logical(cell + vec2<i32>(0, 1))
            + foam_at_logical(cell + vec2<i32>(0, -1)))
            * 0.25,
        foam_sim.diffuse,
    );
    let water_y = foam_surface_at(world);
    let surge = length(raw_velocity);
    let rock_source = max(
        rock_wake_foam(obs, raw_velocity, water_y),
        rock_break_foam(obs, surge, water_y),
    );
    let source = clamp(
        max(
            foam_river_source(world, velocity) * foam_sim.river_gain,
            rock_source * FOAM_SIM_ROCK_GAIN,
        ),
        0.0,
        1.0,
    );
    let foam = clamp(
        max(spread.x * exp(-foam_sim.decay * foam_sim.dt), source),
        0.0,
        1.0,
    );
    let aeration = clamp(
        max(
            spread.y * exp(-foam_sim.aeration_decay * foam_sim.dt),
            source * FOAM_SIM_AERATION,
        ),
        0.0,
        1.0,
    );
    textureStore(foam_next, here, vec4<f32>(foam, aeration, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn foam_clear_strips(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_sim.size || gid.y >= foam_sim.size) {
        return;
    }
    let size = i32(foam_sim.size);
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let strips_x = min(abs(foam_sim.advance_x), size);
    let start_x = select(foam_sim.offset_x + foam_sim.advance_x, foam_sim.offset_x, foam_sim.advance_x > 0);
    let strips_y = min(abs(foam_sim.advance_y), size);
    let start_y = select(foam_sim.offset_y + foam_sim.advance_y, foam_sim.offset_y, foam_sim.advance_y > 0);
    if (!foam_in_strip(cell.x, start_x, strips_x) && !foam_in_strip(cell.y, start_y, strips_y)) {
        return;
    }
    textureStore(foam_rw, cell, vec4<f32>(0.0, 0.0, 0.0, 0.0));
}
