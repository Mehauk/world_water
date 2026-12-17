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

const SWE_WALL_EPSILON: f32 = 1.0e-3;
const SWE_WALL_X: u32 = 1u;
const SWE_WALL_Y: u32 = 2u;

@group(0) @binding(0)
var<uniform> swe: SweSim;

@group(0) @binding(1)
var swe_depth: texture_2d<f32>;

@group(0) @binding(2)
var swe_terrain: texture_2d<f32>;

@group(0) @binding(3)
var<storage, read_write> swe_walls: array<u32>;

@group(0) @binding(5)
var<storage, read_write> swe_wf_x: array<u32>;

@group(0) @binding(6)
var<storage, read_write> swe_wf_y: array<u32>;

fn swe_face_wall(depth_left: f32, terrain_left: f32, depth_right: f32, terrain_right: f32) -> bool {
    let dry_left = depth_left <= SWE_WALL_EPSILON;
    let dry_right = depth_right <= SWE_WALL_EPSILON;
    let left_high = terrain_left > terrain_right + depth_right;
    let right_high = terrain_right > terrain_left + depth_left;
    return (dry_left && left_high) || (dry_right && right_high);
}

@compute @workgroup_size(8, 8)
fn swe_boundaries(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= swe.width || gid.y >= swe.height) {
        return;
    }
    let cell = gid.y * swe.width + gid.x;
    swe_wf_x[cell] = 0u;
    swe_wf_y[cell] = 0u;
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here = vec2<i32>(gx, gy);
    let here_depth = textureLoad(swe_depth, here, 0).x;
    let here_terrain = textureLoad(swe_terrain, here, 0).x;
    var mask = 0u;
    if (gid.x > 0u) {
        let west = vec2<i32>(gx - 1, gy);
        if (swe_face_wall(
            textureLoad(swe_depth, west, 0).x,
            textureLoad(swe_terrain, west, 0).x,
            here_depth,
            here_terrain,
        )) {
            mask = mask | SWE_WALL_X;
        }
    } else {
        mask = mask | SWE_WALL_X;
    }
    if (gid.y > 0u) {
        let south = vec2<i32>(gx, gy - 1);
        if (swe_face_wall(
            textureLoad(swe_depth, south, 0).x,
            textureLoad(swe_terrain, south, 0).x,
            here_depth,
            here_terrain,
        )) {
            mask = mask | SWE_WALL_Y;
        }
    } else {
        mask = mask | SWE_WALL_Y;
    }
    swe_walls[cell] = mask;
}
