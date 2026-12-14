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
var swe_depth: texture_2d<f32>;

@group(0) @binding(2)
var swe_velocity: texture_2d<f32>;

@group(0) @binding(3)
var<storage, read> swe_walls: array<u32>;

@group(0) @binding(4)
var swe_rain: texture_2d<f32>;

@group(0) @binding(5)
var<storage, read> swe_wf_x: array<u32>;

@group(0) @binding(6)
var<storage, read> swe_wf_y: array<u32>;

@group(0) @binding(7)
var swe_depth_out: texture_storage_2d<r32float, write>;

fn swe_upwind(velocity: f32, downstream: f32, here: f32) -> f32 {
    if (velocity <= 0.0) {
        return downstream;
    }
    return here;
}

fn swe_face_flux(velocity: f32, downstream: f32, here: f32, scale: f32) -> f32 {
    let speed = min(abs(velocity), 1.0 / scale) * swe_upwind(velocity, downstream, here);
    if (velocity < 0.0) {
        return -speed;
    }
    return speed;
}

@compute @workgroup_size(8, 8)
fn swe_height(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= swe.width || gid.y >= swe.height) {
        return;
    }
    let cell = gid.y * swe.width + gid.x;
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here_xy = vec2<i32>(gx, gy);
    let here = textureLoad(swe_depth, here_xy, 0).x;
    let scale = swe.time_step / swe.texel;
    let mask = swe_walls[cell];
    var east = 0.0;
    var west = 0.0;
    var north = 0.0;
    var south = 0.0;
    if (gid.x + 1u < swe.width && (swe_walls[cell + 1u] & SWE_WALL_X) == 0u && swe_wf_x[cell + 1u] == 0u) {
        let face = vec2<i32>(gx + 1, gy);
        let u = textureLoad(swe_velocity, face, 0).x;
        east = swe_face_flux(u, textureLoad(swe_depth, face, 0).x, here, scale);
    }
    if (gid.x > 0u && (mask & SWE_WALL_X) == 0u && swe_wf_x[cell] == 0u) {
        let face = vec2<i32>(gx - 1, gy);
        let u = textureLoad(swe_velocity, here_xy, 0).x;
        west = swe_face_flux(u, here, textureLoad(swe_depth, face, 0).x, scale);
    }
    if (gid.y + 1u < swe.height && (swe_walls[cell + swe.width] & SWE_WALL_Y) == 0u && swe_wf_y[cell + swe.width] == 0u) {
        let face = vec2<i32>(gx, gy + 1);
        let v = textureLoad(swe_velocity, face, 0).y;
        north = swe_face_flux(v, textureLoad(swe_depth, face, 0).x, here, scale);
    }
    if (gid.y > 0u && (mask & SWE_WALL_Y) == 0u && swe_wf_y[cell] == 0u) {
        let face = vec2<i32>(gx, gy - 1);
        let v = textureLoad(swe_velocity, here_xy, 0).y;
        south = swe_face_flux(v, here, textureLoad(swe_depth, face, 0).x, scale);
    }
    let rain = textureLoad(swe_rain, here_xy, 0).x;
    let next = max(here - scale * (east - west + north - south) + rain, 0.0);
    textureStore(swe_depth_out, here_xy, vec4<f32>(next, 0.0, 0.0, 0.0));
}
