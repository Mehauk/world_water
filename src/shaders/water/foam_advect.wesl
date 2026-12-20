struct FoamField {
    bounds_min: vec2<f32>,
    inv_size: vec2<f32>,
    offset: vec2<i32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(126)
var<uniform> foam_field: FoamField;

@group(constants::MATERIAL_BIND_GROUP) @binding(127)
var foam_map: texture_2d<f32>;

fn foam_texel_wrap(v: i32, n: i32) -> i32 {
    return ((v % n) + n) % n;
}

fn advected_foam_at(world_xz: vec2<f32>) -> vec2<f32> {
    let n = i32(textureDimensions(foam_map).x);
    let size = vec2<f32>(f32(n), f32(n));
    let local = (world_xz - foam_field.bounds_min) * foam_field.inv_size * size
        - vec2<f32>(0.5);
    if (local.x < -0.5 || local.y < -0.5 || local.x > size.x - 0.5 || local.y > size.y - 0.5) {
        return vec2<f32>(0.0);
    }
    let offset = vec2<f32>(f32(foam_field.offset.x), f32(foam_field.offset.y));
    let pos = local + offset;
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let fx = pos.x - f32(x0);
    let fy = pos.y - f32(y0);
    let ax = foam_texel_wrap(x0, n);
    let bx = foam_texel_wrap(x0 + 1, n);
    let ay = foam_texel_wrap(y0, n);
    let by = foam_texel_wrap(y0 + 1, n);
    let near = mix(
        textureLoad(foam_map, vec2<i32>(ax, ay), 0).rg,
        textureLoad(foam_map, vec2<i32>(bx, ay), 0).rg,
        fx,
    );
    let far = mix(
        textureLoad(foam_map, vec2<i32>(ax, by), 0).rg,
        textureLoad(foam_map, vec2<i32>(bx, by), 0).rg,
        fx,
    );
    return mix(near, far, fy);
}
