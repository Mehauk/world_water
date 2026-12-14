const SS_TILE: u32 = 8u;
const SS_MASK_BIT: u32 = 0x80000000u;
const SS_NAN: u32 = 0x7fc00000u;

struct ScreenSpaceUniform {
    width: u32,
    height: u32,
    tiles_x: u32,
    tiles_y: u32,
}

@group(0) @binding(0)
var<uniform> ss: ScreenSpaceUniform;

@group(0) @binding(1)
var<storage, read> ss_pixel_mask: array<u32>;

@group(0) @binding(2)
var<storage, read_write> ss_tile_flags: array<u32>;

var<workgroup> ss_wg_hit: atomic<u32>;

fn screen_space_grid_xy(vertex_id: u32, instance_id: u32) -> vec2<u32> {
    let quad = vertex_id / 6u;
    let corner = vertex_id % 6u;
    let tri = corner / 3u;
    let s = corner % 3u;
    let x_first = select(1u, 0u, s == 0u);
    let y_first = select(0u, 1u, s == 2u);
    let x_second = select(0u, 1u, s == 1u);
    let y_second = select(0u, 1u, s >= 1u);
    let grid_x = quad + select(x_first, x_second, tri == 1u);
    let grid_y = instance_id + select(y_first, y_second, tri == 1u);
    return vec2<u32>(grid_x, grid_y);
}

fn screen_space_is_water(mask: u32) -> bool {
    return (mask & SS_MASK_BIT) != 0u;
}

fn screen_space_clip(world_pos: vec3<f32>, valid: bool) -> vec3<f32> {
    if (!valid) {
        return vec3<f32>(bitcast<f32>(SS_NAN));
    }
    return world_pos;
}

@compute @workgroup_size(8, 8)
fn screen_space_categorize(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u && lid.y == 0u) {
        atomicStore(&ss_wg_hit, 0u);
    }
    workgroupBarrier();
    let pixel = vec2<u32>(wg.x * SS_TILE + lid.x, wg.y * SS_TILE + lid.y);
    if (pixel.x < ss.width && pixel.y < ss.height) {
        if (screen_space_is_water(ss_pixel_mask[pixel.y * ss.width + pixel.x])) {
            atomicStore(&ss_wg_hit, 1u);
        }
    }
    workgroupBarrier();
    if (lid.x == 0u && lid.y == 0u) {
        ss_tile_flags[wg.y * ss.tiles_x + wg.x] = atomicLoad(&ss_wg_hit);
    }
}
