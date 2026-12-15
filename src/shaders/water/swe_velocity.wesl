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
const SWE_BED_FRICTION: f32 = 0.2;
const SWE_CFL_NUMBER: f32 = 0.5;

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

fn swe_sample_u(p: vec2<f32>) -> f32 {
    let g = vec2<f32>(p.x, p.y - 0.5);
    let x0 = floor(g.x);
    let y0 = floor(g.y);
    let fx = g.x - x0;
    let fy = g.y - y0;
    let a = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0))), 0).x;
    let b = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0))), 0).x;
    let c = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0) + 1)), 0).x;
    let d = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0) + 1)), 0).x;
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

fn swe_sample_v(p: vec2<f32>) -> f32 {
    let g = vec2<f32>(p.x - 0.5, p.y);
    let x0 = floor(g.x);
    let y0 = floor(g.y);
    let fx = g.x - x0;
    let fy = g.y - y0;
    let a = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0))), 0).y;
    let b = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0))), 0).y;
    let c = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0)), swe_clamp_y(i32(y0) + 1)), 0).y;
    let d = textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(i32(x0) + 1), swe_clamp_y(i32(y0) + 1)), 0).y;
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
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here = vec2<i32>(gx, gy);
    let vel = textureLoad(swe_velocity, here, 0).xy;
    let v_at_u = (textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(gx - 1), gy), 0).y
        + vel.y
        + textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(gx - 1), swe_clamp_y(gy + 1)), 0).y
        + textureLoad(swe_velocity, vec2<i32>(gx, swe_clamp_y(gy + 1)), 0).y) * 0.25;
    let u_at_v = (textureLoad(swe_velocity, vec2<i32>(gx, swe_clamp_y(gy - 1)), 0).x
        + vel.x
        + textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(gx + 1), swe_clamp_y(gy - 1)), 0).x
        + textureLoad(swe_velocity, vec2<i32>(swe_clamp_x(gx + 1), gy), 0).x) * 0.25;
    let advect_scale = swe.time_step / swe.texel;
    let u_back = vec2<f32>(f32(gx), f32(gy) + 0.5) - advect_scale * vec2<f32>(vel.x, v_at_u);
    let v_back = vec2<f32>(f32(gx) + 0.5, f32(gy)) - advect_scale * vec2<f32>(u_at_v, vel.y);
    var advected = vec2<f32>(swe_sample_u(u_back), swe_sample_v(v_back)) * swe.damping;
    let depth = textureLoad(swe_depth, here, 0).x;
    let depth_u = 0.5 * (textureLoad(swe_depth, vec2<i32>(swe_clamp_x(gx - 1), gy), 0).x + depth);
    let depth_v = 0.5 * (textureLoad(swe_depth, vec2<i32>(gx, swe_clamp_y(gy - 1)), 0).x + depth);
    if (depth_u > 1.0e-3) {
        advected.x += swe.wind_x * (swe.time_step / max(depth_u, 0.01));
    }
    if (depth_v > 1.0e-3) {
        advected.y += swe.wind_y * (swe.time_step / max(depth_v, 0.01));
    }
    advected.x *= depth_u / (depth_u + swe.time_step * SWE_BED_FRICTION);
    advected.y *= depth_v / (depth_v + swe.time_step * SWE_BED_FRICTION);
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
    let limit = SWE_CFL_NUMBER * swe.texel / swe.time_step;
    let speed = length(advected);
    if (speed > limit) {
        advected *= limit / speed;
    }
    textureStore(swe_velocity_out, here, vec4<f32>(advected, 0.0, 0.0));
}
