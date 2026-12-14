struct LeanSynth {
    size: vec2<u32>,
    radius: f32,
    seed: u32,
    atlas_size: f32,
    flow_gain: f32,
    texel: f32,
    pad0: f32,
}

@group(0) @binding(0)
var<uniform> ls: LeanSynth;

@group(0) @binding(1)
var lean_mean: texture_2d<f32>;

@group(0) @binding(2)
var lean_moments: texture_2d<f32>;

@group(0) @binding(3)
var lean_flow: texture_2d<f32>;

@group(0) @binding(4)
var lean_out_mean: texture_storage_2d<rg32float, write>;

@group(0) @binding(5)
var lean_out_moments: texture_storage_2d<rgba16float, write>;

struct LeanTriangle {
    c0: vec2<i32>,
    c1: vec2<i32>,
    c2: vec2<i32>,
    w0: f32,
    w1: f32,
    w2: f32,
}

fn lean_smooth(b: f32) -> f32 {
    return b * b * (3.0 - 2.0 * b);
}

fn lean_lattice(p: vec2<f32>) -> LeanTriangle {
    let sqrt3 = 1.7320508;
    let a = sqrt3 * ls.radius;
    let u = (p.x - p.y / sqrt3) / a;
    let v = (2.0 * p.y) / (sqrt3 * a);
    let i = floor(u);
    let j = floor(v);
    let fx = u - i;
    let fy = v - j;
    var tri: LeanTriangle;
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
    let s0 = lean_smooth(b0);
    let s1 = lean_smooth(b1);
    let s2 = lean_smooth(b2);
    let norm = max(sqrt(s0 * s0 + s1 * s1 + s2 * s2), 1.0e-6);
    tri.w0 = s0 / norm;
    tri.w1 = s1 / norm;
    tri.w2 = s2 / norm;
    return tri;
}

fn lean_center(corner: vec2<i32>) -> vec2<f32> {
    let sqrt3 = 1.7320508;
    let a = sqrt3 * ls.radius;
    return vec2<f32>(
        a * (f32(corner.x) + 0.5 * f32(corner.y)),
        f32(corner.y) * 1.5 * ls.radius,
    );
}

fn lean_tile_id(corner: vec2<i32>) -> u32 {
    var h = (bitcast<u32>(corner.x) * 0x9E3779B1u)
        ^ (bitcast<u32>(corner.y) * 0x85EBCA77u)
        ^ (ls.seed * 0x27220A95u);
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h ^ (h >> 13u);
    return h;
}

fn lean_flow_texel(world_xy: vec2<f32>) -> vec2<i32> {
    let dims = vec2<i32>(textureDimensions(lean_flow));
    let cell = vec2<i32>(floor(world_xy / ls.texel));
    return vec2<i32>(
        ((cell.x % dims.x) + dims.x) % dims.x,
        ((cell.y % dims.y) + dims.y) % dims.y,
    );
}

fn lean_wrap_texel(p: vec2<i32>, dims: vec2<i32>) -> vec2<i32> {
    return vec2<i32>(((p.x % dims.x) + dims.x) % dims.x, ((p.y % dims.y) + dims.y) % dims.y);
}

fn lean_atlas_texels(corner: vec2<i32>, world: vec2<f32>, rot: mat2x2<f32>) -> vec2<f32> {
    let hash = lean_tile_id(corner);
    let off = vec2<f32>(
        f32((hash >> 4u) % 1024u) / 1024.0,
        f32((hash >> 14u) % 1024u) / 1024.0,
    ) * ls.atlas_size;
    let local = rot * (world - lean_center(corner)) + off;
    let wrapped = local - floor(local / ls.atlas_size) * ls.atlas_size;
    let dims = vec2<f32>(vec2<i32>(textureDimensions(lean_mean)));
    return wrapped * (dims / ls.atlas_size);
}

fn lean_mean_bilinear(texels: vec2<f32>) -> vec2<f32> {
    let dims = vec2<i32>(textureDimensions(lean_mean));
    let pos = texels - vec2<f32>(0.5);
    let lo = floor(pos);
    let f = pos - lo;
    let lx = i32(lo.x);
    let ly = i32(lo.y);
    let a = textureLoad(lean_mean, lean_wrap_texel(vec2<i32>(lx, ly), dims), 0).xy;
    let b = textureLoad(lean_mean, lean_wrap_texel(vec2<i32>(lx + 1, ly), dims), 0).xy;
    let c = textureLoad(lean_mean, lean_wrap_texel(vec2<i32>(lx, ly + 1), dims), 0).xy;
    let d = textureLoad(lean_mean, lean_wrap_texel(vec2<i32>(lx + 1, ly + 1), dims), 0).xy;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn lean_moments_bilinear(texels: vec2<f32>) -> vec3<f32> {
    let dims = vec2<i32>(textureDimensions(lean_moments));
    let pos = texels - vec2<f32>(0.5);
    let lo = floor(pos);
    let f = pos - lo;
    let lx = i32(lo.x);
    let ly = i32(lo.y);
    let a = textureLoad(lean_moments, lean_wrap_texel(vec2<i32>(lx, ly), dims), 0).xyz;
    let b = textureLoad(lean_moments, lean_wrap_texel(vec2<i32>(lx + 1, ly), dims), 0).xyz;
    let c = textureLoad(lean_moments, lean_wrap_texel(vec2<i32>(lx, ly + 1), dims), 0).xyz;
    let d = textureLoad(lean_moments, lean_wrap_texel(vec2<i32>(lx + 1, ly + 1), dims), 0).xyz;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

@compute @workgroup_size(8, 8)
fn lean_synthesize(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ls.size.x || gid.y >= ls.size.y) {
        return;
    }
    let cell = vec2<i32>(vec2<u32>(gid.x, gid.y));
    let world = vec2<f32>(vec2<u32>(gid.x, gid.y)) * ls.texel;
    let flow = textureLoad(lean_flow, cell, 0).xy;
    let theta = atan2(flow.y, flow.x) * ls.flow_gain;
    let cs = cos(theta);
    let sn = sin(theta);
    let tri = lean_lattice(world);
    var bx = 0.0;
    var by = 0.0;
    var mxx = 0.0;
    var myy = 0.0;
    var mxy = 0.0;
    let corners = array<vec2<i32>, 3>(tri.c0, tri.c1, tri.c2);
    let weights = array<f32, 3>(tri.w0, tri.w1, tri.w2);
    let mean_norm = max(tri.w0 + tri.w1 + tri.w2, 1.0e-6);
    let cov_norm = max(tri.w0 * tri.w0 + tri.w1 * tri.w1 + tri.w2 * tri.w2, 1.0e-6);
    for (var k: u32 = 0u; k < 3u; k = k + 1u) {
        let centre = lean_center(corners[k]);
        let hex_flow = textureLoad(lean_flow, lean_flow_texel(centre), 0).xy;
        let hex_theta = atan2(hex_flow.y, hex_flow.x) * ls.flow_gain;
        let hcs = cos(hex_theta);
        let hsn = sin(hex_theta);
        let rot = mat2x2<f32>(hcs, -hsn, hsn, hcs);
        let m = weights[k] / mean_norm;
        let n = weights[k] / sqrt(cov_norm);
        let texels = lean_atlas_texels(corners[k], world, rot);
        let mean = lean_mean_bilinear(texels);
        let moments = lean_moments_bilinear(texels);
        bx += m * mean.x;
        by += m * mean.y;
        mxx += n * n * (moments.x - mean.x * mean.x);
        myy += n * n * (moments.y - mean.y * mean.y);
        mxy += n * n * (moments.z - mean.x * mean.y);
    }
    let rbx = cs * bx - sn * by;
    let rby = sn * bx + cs * by;
    let c00 = mxx;
    let c01 = mxy;
    let c11 = myy;
    let sxx = cs * cs * c00 - 2.0 * sn * cs * c01 + sn * sn * c11;
    let syy = sn * sn * c00 + 2.0 * sn * cs * c01 + cs * cs * c11;
    let sxy = sn * cs * (c00 - c11) + (cs * cs - sn * sn) * c01;
    textureStore(lean_out_mean, cell, vec4<f32>(rbx, rby, 0.0, 0.0));
    textureStore(
        lean_out_moments,
        cell,
        vec4<f32>(sxx + rbx * rbx, syy + rby * rby, sxy + rbx * rby, 0.0),
    );
}
