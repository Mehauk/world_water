struct SweField {
    bounds_min: vec2<f32>,
    texel: f32,
    width: f32,
    height: f32,
    gain: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(125)
var swe_depth_map: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(126)
var swe_foam_map: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(127)
var<uniform> swe_field: SweField;

fn swe_live() -> bool {
    return swe_field.gain > 0.0
        && swe_field.width > 1.0
        && swe_field.height > 1.0
        && swe_field.texel > 0.0;
}

fn swe_covers(world_xz: vec2<f32>) -> bool {
    let at = world_xz - swe_field.bounds_min;
    let span = vec2<f32>(swe_field.texel * swe_field.width, swe_field.texel * swe_field.height);
    return at.x >= 0.0 && at.y >= 0.0 && at.x <= span.x && at.y <= span.y;
}

fn swe_clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(swe_field.width) - 1);
}

fn swe_clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(swe_field.height) - 1);
}

fn swe_sample(map: texture_2d<f32>, world_xz: vec2<f32>) -> f32 {
    let p = (world_xz - swe_field.bounds_min) / swe_field.texel - vec2<f32>(0.5);
    let o = floor(p);
    let f = p - o;
    let ox = i32(o.x);
    let oy = i32(o.y);
    let h00 = textureLoad(map, vec2<i32>(swe_clamp_x(ox), swe_clamp_y(oy)), 0).r;
    let h10 = textureLoad(map, vec2<i32>(swe_clamp_x(ox + 1), swe_clamp_y(oy)), 0).r;
    let h01 = textureLoad(map, vec2<i32>(swe_clamp_x(ox), swe_clamp_y(oy + 1)), 0).r;
    let h11 = textureLoad(map, vec2<i32>(swe_clamp_x(ox + 1), swe_clamp_y(oy + 1)), 0).r;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

fn swe_depth_at(world_xz: vec2<f32>) -> f32 {
    if (!swe_live() || !swe_covers(world_xz)) {
        return 0.0;
    }
    return swe_sample(swe_depth_map, world_xz) * swe_field.gain;
}

fn swe_foam_at(world_xz: vec2<f32>) -> f32 {
    if (!swe_live() || !swe_covers(world_xz)) {
        return 0.0;
    }
    return swe_sample(swe_foam_map, world_xz) * swe_field.gain;
}
