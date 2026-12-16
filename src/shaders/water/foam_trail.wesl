import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_r};

const FOAM_ORBITAL: f32 = 1.6;
const FOAM_TRAIL_RATE: f32 = 6.0;
const FOAM_CLIFF_SLOPE: f32 = 0.45;
const FOAM_CLIFF_GAIN: f32 = 1.5;

struct FoamTrail {
    texel: f32,
    time_step: f32,
    decay: f32,
    diffusion: f32,
    steep_min: f32,
    steep_max: f32,
    steep_scale: f32,
    surf_gain: f32,
    surf_depth: f32,
    water_height: f32,
    drift: vec2<f32>,
    size: u32,
    offset_x: i32,
    offset_y: i32,
    sponge: f32,
    velocity_size: u32,
}

@group(0) @binding(0)
var<uniform> foam_trail: FoamTrail;

@group(0) @binding(1)
var foam_field: texture_2d<f32>;

@group(0) @binding(2)
var foam_out: texture_storage_2d<r16float, write>;

@group(0) @binding(3)
var foam_source: texture_2d<f32>;

@group(0) @binding(4)
var foam_wave: texture_2d<f32>;

@group(0) @binding(5)
var foam_velocity: texture_2d<f32>;

@group(0) @binding(6)
var foam_terrain: texture_2d<f32>;

@group(0) @binding(7)
var<uniform> foam_terrain_field: WorldField;

fn foam_wrap(cell: vec2<i32>) -> vec2<i32> {
    let size = i32(foam_trail.size);
    return vec2<i32>(
        ((cell.x % size) + size) % size,
        ((cell.y % size) + size) % size,
    );
}

fn foam_cell(gid: vec3<u32>) -> vec2<i32> {
    return foam_wrap(
        vec2<i32>(i32(gid.x), i32(gid.y))
            + vec2<i32>(foam_trail.offset_x, foam_trail.offset_y),
    );
}

fn foam_held(cell: vec2<i32>) -> f32 {
    return textureLoad(foam_field, foam_wrap(cell), 0).r;
}

fn foam_ground_face(world: vec2<f32>) -> f32 {
    let probe = max(foam_trail.texel, 0.05);
    let east = field2d_sample_r(foam_terrain, foam_terrain_field, world + vec2<f32>(probe, 0.0));
    let west = field2d_sample_r(foam_terrain, foam_terrain_field, world - vec2<f32>(probe, 0.0));
    let north = field2d_sample_r(foam_terrain, foam_terrain_field, world + vec2<f32>(0.0, probe));
    let south = field2d_sample_r(foam_terrain, foam_terrain_field, world - vec2<f32>(0.0, probe));
    return length(vec2<f32>(east - west, north - south)) / (2.0 * probe);
}

fn foam_wave_at(cell: vec2<i32>) -> f32 {
    return textureLoad(foam_wave, foam_wrap(cell), 0).r;
}

fn foam_wave_slope(cell: vec2<i32>) -> vec2<f32> {
    let over = 0.5 / foam_trail.texel;
    return vec2<f32>(
        foam_wave_at(cell + vec2<i32>(1, 0)) - foam_wave_at(cell - vec2<i32>(1, 0)),
        foam_wave_at(cell + vec2<i32>(0, 1)) - foam_wave_at(cell - vec2<i32>(0, 1)),
    ) * over;
}

fn foam_bilinear(p: vec2<f32>) -> f32 {
    let o = floor(p);
    let f = p - o;
    let ox = i32(o.x);
    let oy = i32(o.y);
    let a = foam_held(vec2<i32>(ox, oy));
    let b = foam_held(vec2<i32>(ox + 1, oy));
    let c = foam_held(vec2<i32>(ox, oy + 1));
    let d = foam_held(vec2<i32>(ox + 1, oy + 1));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn foam_current(here: vec2<i32>) -> vec2<f32> {
    if (foam_trail.velocity_size <= 1u) {
        return vec2<f32>(0.0);
    }
    return textureLoad(foam_velocity, here, 0).xy;
}

@compute @workgroup_size(8, 8)
fn foam_trail_generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_trail.size || gid.y >= foam_trail.size) {
        return;
    }
    let here = foam_cell(gid);
    let slope = foam_wave_slope(here);
    let steep = clamp(
        (length(slope) - foam_trail.steep_min)
            / max(foam_trail.steep_max - foam_trail.steep_min, 1.0e-5),
        0.0,
        1.0,
    ) * foam_trail.steep_scale;
    var surf: f32 = 0.0;
    if (foam_terrain_field.inv_size.x > 0.0) {
        let world = (vec2<f32>(here) + vec2<f32>(0.5)) * foam_trail.texel;
        let depth = foam_trail.water_height - field2d_sample_r(foam_terrain, foam_terrain_field, world);
        if (depth > 0.0 && depth < foam_trail.surf_depth) {
            let face = smoothstep(FOAM_CLIFF_SLOPE, 2.0 * FOAM_CLIFF_SLOPE, foam_ground_face(world));
            surf = (1.0 - depth / foam_trail.surf_depth)
                * length(slope)
                * foam_trail.surf_gain
                * (1.0 + FOAM_CLIFF_GAIN * face);
        }
    }
    let rate = foam_trail.time_step * FOAM_TRAIL_RATE;
    let source = textureLoad(foam_source, here, 0).r;
    let value = clamp(foam_held(here) + source + (steep + surf) * rate, 0.0, 1.0);
    textureStore(foam_out, here, vec4<f32>(value, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn foam_trail_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_trail.size || gid.y >= foam_trail.size) {
        return;
    }
    let here = foam_cell(gid);
    let velocity = foam_current(here)
        + foam_trail.drift
        + foam_wave_slope(here) * FOAM_ORBITAL;
    let back = vec2<f32>(here) - (foam_trail.time_step / foam_trail.texel) * velocity;
    textureStore(foam_out, here, vec4<f32>(foam_bilinear(back), 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn foam_trail_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_trail.size || gid.y >= foam_trail.size) {
        return;
    }
    let here = foam_cell(gid);
    let value = foam_held(here);
    let lap = foam_held(here + vec2<i32>(1, 0))
        + foam_held(here - vec2<i32>(1, 0))
        + foam_held(here + vec2<i32>(0, 1))
        + foam_held(here - vec2<i32>(0, 1))
        - 4.0 * value;
    let size = f32(foam_trail.size);
    let edge = min(
        min(f32(gid.x), size - 1.0 - f32(gid.x)),
        min(f32(gid.y), size - 1.0 - f32(gid.y)),
    );
    let sponge = smoothstep(0.0, max(foam_trail.sponge, 1.0), edge);
    let next = clamp((value + foam_trail.diffusion * lap) * foam_trail.decay * sponge, 0.0, 1.0);
    textureStore(foam_out, here, vec4<f32>(next, 0.0, 0.0, 0.0));
}
