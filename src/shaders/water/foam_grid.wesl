import package::shaders::water::wave_grid::SurfaceWaveField;

@group(constants::MATERIAL_BIND_GROUP) @binding(123)
var foam_advected_texture: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(124)
var<uniform> foam_advected_field: SurfaceWaveField;

fn foam_advected_live() -> bool {
    return foam_advected_field.gain > 0.0
        && foam_advected_field.size > 1.0
        && foam_advected_field.texel > 0.0;
}

fn foam_advected_load(x: i32, y: i32) -> f32 {
    let size = i32(foam_advected_field.size);
    let cx = ((x % size) + size) % size;
    let cy = ((y % size) + size) % size;
    return textureLoad(foam_advected_texture, vec2<i32>(cx, cy), 0).r;
}

fn foam_advected_uv(world_xz: vec2<f32>) -> vec2<f32> {
    return (world_xz - foam_advected_field.bounds_min)
        / (foam_advected_field.texel * foam_advected_field.size);
}

fn foam_advected_at(world_xz: vec2<f32>) -> f32 {
    if (!foam_advected_live()) {
        return 0.0;
    }
    let uv = foam_advected_uv(world_xz);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    let p = world_xz / foam_advected_field.texel - vec2<f32>(0.5);
    let o = floor(p);
    let f = p - o;
    let ox = i32(o.x);
    let oy = i32(o.y);
    let h00 = foam_advected_load(ox, oy);
    let h10 = foam_advected_load(ox + 1, oy);
    let h01 = foam_advected_load(ox, oy + 1);
    let h11 = foam_advected_load(ox + 1, oy + 1);
    let value = mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * foam_advected_field.size;
    let fade = smoothstep(0.0, max(foam_advected_field.fade * foam_advected_field.size, 1.0), edge);
    return value * fade * foam_advected_field.gain;
}
