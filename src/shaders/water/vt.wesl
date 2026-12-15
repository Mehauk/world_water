const VT_TILE_INNER: u32 = 128u;
const VT_TILE_STRIDE: u32 = 130u;

struct VtFrame {
    world_min: vec2<i32>,
    span: u32,
    tile_world_size: f32,
    pad0: u32,
    lod1_world_size: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(128)
var<uniform> vt_frame: VtFrame;

@group(constants::MATERIAL_BIND_GROUP) @binding(129)
var vt_table: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(130)
var vt_height_pool: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(131)
var vt_flow_pool: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(132)
var vt_distance_pool: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(133)
var vt_material_pool: texture_2d<f32>;

fn vt_is_live(vat_texel: vec4<f32>) -> bool {
    return vat_texel.w >= 1.0;
}

fn vt_is_flat(vat_texel: vec4<f32>) -> bool {
    return vat_texel.w == 2.0;
}

fn vt_vat_texel(frame: VtFrame, world: vec2<f32>) -> vec2<i32> {
    let tile = vec2<i32>(i32(floor(world.x / frame.tile_world_size)), i32(floor(world.y / frame.tile_world_size)));
    return tile - frame.world_min;
}

fn vt_vat_at(vat: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> vec4<f32> {
    let texel = vt_vat_texel(frame, world);
    let limit = i32(frame.span);
    if (texel.x < 0 || texel.y < 0 || texel.x >= limit || texel.y >= limit) {
        return vec4<f32>(0.0);
    }
    return textureLoad(vat, texel, 0);
}

fn vt_lod_world_size(frame: VtFrame, lod: f32) -> f32 {
    return select(frame.tile_world_size, frame.lod1_world_size, lod >= 1.0);
}

fn vt_tile_uv(frame: VtFrame, world: vec2<f32>, lod: f32) -> vec2<f32> {
    let scaled = world / vt_lod_world_size(frame, lod);
    return scaled - floor(scaled);
}

fn vt_pool_origin(vat_texel: vec4<f32>) -> vec2<f32> {
    return (vat_texel.xy - vec2<f32>(1.0)) * vec2<f32>(f32(VT_TILE_STRIDE));
}

fn vt_bilinear(pool: texture_2d<f32>, origin: vec2<f32>, uv: vec2<f32>) -> vec4<f32> {
    let inner = f32(VT_TILE_INNER);
    let f = clamp(uv * inner - 0.5, vec2<f32>(-0.5), vec2<f32>(inner - 0.5));
    let lower = floor(f);
    let blend = f - lower;
    let base = vec2<i32>(origin) + vec2<i32>(1, 1) + vec2<i32>(i32(lower.x), i32(lower.y));
    let a = textureLoad(pool, base, 0);
    let b = textureLoad(pool, base + vec2<i32>(1, 0), 0);
    let c = textureLoad(pool, base + vec2<i32>(0, 1), 0);
    let d = textureLoad(pool, base + vec2<i32>(1, 1), 0);
    return mix(mix(a, b, blend.x), mix(c, d, blend.x), blend.y);
}

fn vt_nearest(pool: texture_2d<f32>, origin: vec2<f32>, uv: vec2<f32>) -> vec4<f32> {
    let inner = f32(VT_TILE_INNER);
    let index = clamp(floor(uv * inner), vec2<f32>(0.0), vec2<f32>(inner - 1.0));
    return textureLoad(pool, vec2<i32>(origin) + vec2<i32>(1, 1) + vec2<i32>(i32(index.x), i32(index.y)), 0);
}

fn vt_sample_distance(vat: texture_2d<f32>, distance_pool: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> f32 {
    let entry = vt_vat_at(vat, frame, world);
    if (!vt_is_live(entry) || vt_is_flat(entry)) {
        return 0.0;
    }
    return vt_bilinear(distance_pool, vt_pool_origin(entry), vt_tile_uv(frame, world, entry.z)).x;
}

fn vt_vertex_dry(vat: texture_2d<f32>, distance_pool: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> bool {
    let entry = vt_vat_at(vat, frame, world);
    if (!vt_is_live(entry)) {
        return true;
    }
    if (vt_is_flat(entry)) {
        return false;
    }
    return vt_sample_distance(vat, distance_pool, frame, world) <= 0.0;
}

fn vt_sample_height(vat: texture_2d<f32>, height_pool: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> f32 {
    let entry = vt_vat_at(vat, frame, world);
    if (vt_is_flat(entry)) {
        return entry.z;
    }
    if (!vt_is_live(entry)) {
        return 0.0;
    }
    return vt_bilinear(height_pool, vt_pool_origin(entry), vt_tile_uv(frame, world, entry.z)).x;
}

fn vt_sample_flow(vat: texture_2d<f32>, flow_pool: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> vec2<f32> {
    let entry = vt_vat_at(vat, frame, world);
    if (!vt_is_live(entry) || vt_is_flat(entry)) {
        return vec2<f32>(0.0);
    }
    return vt_bilinear(flow_pool, vt_pool_origin(entry), vt_tile_uv(frame, world, entry.z)).xy;
}

fn vt_sample_material_id(vat: texture_2d<f32>, material_pool: texture_2d<f32>, frame: VtFrame, world: vec2<f32>) -> u32 {
    let entry = vt_vat_at(vat, frame, world);
    if (!vt_is_live(entry) || vt_is_flat(entry)) {
        return 0u;
    }
    return u32(vt_nearest(material_pool, vt_pool_origin(entry), vt_tile_uv(frame, world, entry.z)).x + 0.5);
}

fn vt_live(world: vec2<f32>) -> bool {
    return vt_is_live(vt_vat_at(vt_table, vt_frame, world));
}

fn vt_body_id(world: vec2<f32>) -> u32 {
    return vt_sample_material_id(vt_table, vt_material_pool, vt_frame, world);
}

fn vt_bound_body_id(fallback: f32, world: vec2<f32>) -> u32 {
    let paged = vt_body_id(world);
    return select(u32(fallback + 0.5), paged, paged > 0u);
}

fn vt_bound_height(world: vec2<f32>) -> f32 {
    return vt_sample_height(vt_table, vt_height_pool, vt_frame, world);
}

fn vt_bound_flow(world: vec2<f32>) -> vec2<f32> {
    return vt_sample_flow(vt_table, vt_flow_pool, vt_frame, world);
}

fn vt_bound_distance(world: vec2<f32>) -> f32 {
    return vt_sample_distance(vt_table, vt_distance_pool, vt_frame, world);
}

fn vt_bound_blend(world: vec2<f32>) -> f32 {
    let entry = vt_vat_at(vt_table, vt_frame, world);
    if (!vt_is_live(entry) || vt_is_flat(entry)) {
        return 0.0;
    }
    return vt_nearest(vt_material_pool, vt_pool_origin(entry), vt_tile_uv(vt_frame, world, entry.z)).y;
}
