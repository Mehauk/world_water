struct HexTiling {
    radius: f32,
    exemplar_size: f32,
    exemplar_tiles: u32,
    seed: u32,
    size: vec2<u32>,
    texel: f32,
    origin_x: f32,
    origin_y: f32,
    flow_gain: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0)
var<uniform> ht: HexTiling;

@group(0) @binding(1)
var ht_flow: texture_2d<f32>;

@group(0) @binding(2)
var ht_exemplar: texture_2d_array<f32>;

@group(0) @binding(3)
var ht_out: texture_storage_2d<r32float, write>;

@group(0) @binding(4)
var ht_out_slope: texture_storage_2d<rg16float, write>;

struct HexTriangle {
    c0: vec2<i32>,
    c1: vec2<i32>,
    c2: vec2<i32>,
    w0: f32,
    w1: f32,
    w2: f32,
}

fn ht_smooth(b: f32) -> f32 {
    return b * b * (3.0 - 2.0 * b);
}

fn ht_lattice(p: vec2<f32>) -> HexTriangle {
    let sqrt3 = 1.7320508;
    let a = sqrt3 * ht.radius;
    let u = (p.x - p.y / sqrt3) / a;
    let v = (2.0 * p.y) / (sqrt3 * a);
    let i = floor(u);
    let j = floor(v);
    let fx = u - i;
    let fy = v - j;
    var tri: HexTriangle;
    var b0: f32;
    var b1: f32;
    var b2: f32;
    if (fx + fy <= 1.0) {
        tri.c0 = vec2<i32>(i32(i), i32(j));
        tri.c1 = vec2<i32>(i32(i) + 1, i32(j));
        tri.c2 = vec2<i32>(i32(i), i32(j) + 1);
        b0 = 1.0 - fx - fy;
        b1 = fx;
        b2 = fy;
    } else {
        tri.c0 = vec2<i32>(i32(i) + 1, i32(j));
        tri.c1 = vec2<i32>(i32(i), i32(j) + 1);
        tri.c2 = vec2<i32>(i32(i) + 1, i32(j) + 1);
        b0 = fx + fy - 1.0;
        b1 = 1.0 - fx;
        b2 = 1.0 - fy;
    }
    let s0 = ht_smooth(b0);
    let s1 = ht_smooth(b1);
    let s2 = ht_smooth(b2);
    let norm = max(sqrt(s0 * s0 + s1 * s1 + s2 * s2), 1.0e-6);
    tri.w0 = s0 / norm;
    tri.w1 = s1 / norm;
    tri.w2 = s2 / norm;
    return tri;
}

fn ht_center(corner: vec2<i32>) -> vec2<f32> {
    let sqrt3 = 1.7320508;
    let a = sqrt3 * ht.radius;
    return vec2<f32>(
        a * (f32(corner.x) + 0.5 * f32(corner.y)),
        f32(corner.y) * 1.5 * ht.radius,
    );
}

fn ht_tile_id(corner: vec2<i32>) -> u32 {
    var h = (bitcast<u32>(corner.x) * 0x9E3779B1u)
        ^ (bitcast<u32>(corner.y) * 0x85EBCA77u)
        ^ (ht.seed * 0x27220A95u);
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h ^ (h >> 13u);
    return h;
}

fn ht_flow_texel(world_xy: vec2<f32>) -> vec2<i32> {
    let dims = vec2<i32>(textureDimensions(ht_flow));
    let cell = vec2<i32>(floor(world_xy / ht.texel));
    return vec2<i32>(
        ((cell.x % dims.x) + dims.x) % dims.x,
        ((cell.y % dims.y) + dims.y) % dims.y,
    );
}

fn ht_wrap_texel(p: vec2<i32>, dims: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(((p.x % dims.x) + dims.x) % dims.x, ((p.y % dims.y) + dims.y) % dims.y);
}

fn ht_exemplar_bilinear(texels: vec2<f32>, tile: i32) -> f32 {
    let dims = vec2<i32>(textureDimensions(ht_exemplar));
    let pos = texels - vec2<f32>(0.5);
    let lo = floor(pos);
    let f = pos - lo;
    let lx = i32(lo.x);
    let ly = i32(lo.y);
    let a = textureLoad(ht_exemplar, ht_wrap_texel(vec2<i32>(lx, ly), dims), tile, 0).x;
    let b = textureLoad(ht_exemplar, ht_wrap_texel(vec2<i32>(lx + 1, ly), dims), tile, 0).x;
    let c = textureLoad(ht_exemplar, ht_wrap_texel(vec2<i32>(lx, ly + 1), dims), tile, 0).x;
    let d = textureLoad(ht_exemplar, ht_wrap_texel(vec2<i32>(lx + 1, ly + 1), dims), tile, 0).x;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

struct HexSample {
    height: f32,
    slope: vec2<f32>,
}

fn ht_sample(corner: vec2<i32>, world: vec2<f32>) -> HexSample {
    let hash = ht_tile_id(corner);
    let tile = i32(hash % ht.exemplar_tiles);
    let off = vec2<f32>(
        f32((hash >> 4u) % 1024u) / 1024.0,
        f32((hash >> 14u) % 1024u) / 1024.0,
    ) * ht.exemplar_size;
    let centre = ht_center(corner);
    let flow = textureLoad(ht_flow, ht_flow_texel(centre), 0).xy;
    let theta = atan2(flow.y, flow.x) * ht.flow_gain;
    let c = cos(-theta);
    let s = sin(-theta);
    let rot = mat2x2<f32>(c, s, -s, c);
    let local = rot * (world - centre) + off;
    let wrapped = local - floor(local / ht.exemplar_size) * ht.exemplar_size;
    let dims = vec2<f32>(vec2<i32>(textureDimensions(ht_exemplar)));
    let per_metre = dims / ht.exemplar_size;
    let texels = wrapped * per_metre;
    let height = ht_exemplar_bilinear(texels, tile);
    let gx = (ht_exemplar_bilinear(texels + vec2<f32>(1.0, 0.0), tile)
        - ht_exemplar_bilinear(texels - vec2<f32>(1.0, 0.0), tile)) * 0.5;
    let gy = (ht_exemplar_bilinear(texels + vec2<f32>(0.0, 1.0), tile)
        - ht_exemplar_bilinear(texels - vec2<f32>(0.0, 1.0), tile)) * 0.5;
    let atlas_slope = vec2<f32>(gx, gy) * per_metre;
    return HexSample(height, transpose(rot) * atlas_slope);
}

@compute @workgroup_size(8, 8)
fn hex_tiling_displace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ht.size.x || gid.y >= ht.size.y) {
        return;
    }
    let cell = vec2<i32>(vec2<u32>(gid.x, gid.y));
    let world = vec2<f32>(vec2<u32>(gid.x, gid.y)) * ht.texel + vec2<f32>(ht.origin_x, ht.origin_y);
    let tri = ht_lattice(world);
    let corners = array<vec2<i32>, 3>(tri.c0, tri.c1, tri.c2);
    let weights = array<f32, 3>(tri.w0, tri.w1, tri.w2);
    var height = 0.0;
    var slope = vec2<f32>(0.0);
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let s = ht_sample(corners[k], world);
        height += weights[k] * s.height;
        slope += weights[k] * s.slope;
    }
    textureStore(ht_out, cell, vec4<f32>(height, 0.0, 0.0, 0.0));
    textureStore(ht_out_slope, cell, vec4<f32>(slope.x, slope.y, 0.0, 0.0));
}
