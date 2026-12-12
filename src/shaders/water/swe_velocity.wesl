struct SweSim {
    gravity: f32,
    texel: f32,
    time_step: f32,
    damping: f32,
    wind_x: f32,
    wind_y: f32,
    width: u32,
    height: u32,
    substeps: u32,
    pad0: u32,
}

const SWE_WALL_X: u32 = 1u;
const SWE_WALL_Y: u32 = 2u;

@group(0) @binding(0)
var<uniform> swe: SweSim;

@group(0) @binding(1)
var swe_velocity: texture_2d<f32>;

@group(0) @binding(2)
var swe_depth: texture_2d<f32>;

@group(0) @binding(3)
var swe_terrain: texture_2d<f32>;

@group(0) @binding(4)
var<storage, read> swe_walls: array<u32>;

@group(0) @binding(5)
var swe_velocity_out: texture_storage_2d<rg32float, write>;

fn swe_clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(swe.width) - 1);
}

fn swe_clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(swe.height) - 1);
}

fn swe_sample_velocity(p: vec2<f32>) -> vec2<f32> {
    let x0 = floor(p.x);
    let y0 = floor(p.y);
    let fx = p.x - x0;
    let fy = p.y - y0;
    let a = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0))), 0).xy;
    let b = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0))), 0).xy;
    let c = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0) + 1)), 0).xy;
    let d = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0) + 1)), 0).xy;
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

fn swe_eta(coord: vec2<i32>) -> f32 {
    return textureLoad(swe_depth, coord, 0).x + textureLoad(swe_terrain, coord, 0).x;
}

@compute @workgroup_size(8, 8)
fn swe_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= swe.width || gid.y >= swe.height) {
        return;
    }
    let cell = gid.y * swe.width + gid.x;
    let mask = swe_walls[cell];
    let here = vec2<i32>(i32(gid.x), i32(gid.y));
    let vel = textureLoad(swe_velocity, here, 0).xy;
    let back = vec2<f32>(here) - (swe.time_step / swe.texel) * vel;
    var advected = swe_sample_velocity(back) * swe.damping;
    let scale = swe.gravity * swe.time_step / swe.texel;
    if (gid.x == 0u || (mask & SWE_WALL_X) != 0u) {
        advected.x = 0.0;
    } else {
        advected.x -= scale * (swe_eta(here) - swe_eta(vec2<i32>(here.x - 1, here.y)));
    }
    if (gid.y == 0u || (mask & SWE_WALL_Y) != 0u) {
        advected.y = 0.0;
    } else {
        advected.y -= scale * (swe_eta(here) - swe_eta(vec2<i32>(here.x, here.y - 1)));
    }
    let depth = textureLoad(swe_depth, here, 0).x;
    if (depth > 1.0e-3) {
        let gain = swe.time_step / max(depth, 0.01);
        advected += vec2<f32>(swe.wind_x, swe.wind_y) * gain;
    }
    textureStore(swe_velocity_out, here, vec4<f32>(advected, 0.0, 0.0));
}
