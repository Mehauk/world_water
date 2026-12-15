struct SurfaceWaveField {
    bounds_min: vec2<f32>,
    texel: f32,
    size: f32,
    gain: f32,
    fade: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(121)
var wave_grid_texture: texture_2d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(122)
var<uniform> wave_grid: SurfaceWaveField;

fn wave_grid_live() -> bool {
    return wave_grid.gain > 0.0 && wave_grid.size > 1.0 && wave_grid.texel > 0.0;
}

fn wave_grid_load(x: i32, y: i32) -> f32 {
    let size = i32(wave_grid.size);
    let cx = ((x % size) + size) % size;
    let cy = ((y % size) + size) % size;
    return textureLoad(wave_grid_texture, vec2<i32>(cx, cy), 0).r;
}

fn wave_grid_raw(world_xz: vec2<f32>) -> f32 {
    let p = world_xz / wave_grid.texel - vec2<f32>(0.5);
    let o = floor(p);
    let f = p - o;
    let ox = i32(o.x);
    let oy = i32(o.y);
    let h00 = wave_grid_load(ox, oy);
    let h10 = wave_grid_load(ox + 1, oy);
    let h01 = wave_grid_load(ox, oy + 1);
    let h11 = wave_grid_load(ox + 1, oy + 1);
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

fn wave_grid_uv(world_xz: vec2<f32>) -> vec2<f32> {
    return (world_xz - wave_grid.bounds_min) / (wave_grid.texel * wave_grid.size);
}

fn wave_grid_center() -> vec2<f32> {
    return wave_grid.bounds_min + vec2<f32>(wave_grid.texel * wave_grid.size * 0.5);
}

fn wave_grid_fade(world_xz: vec2<f32>) -> f32 {
    let uv = wave_grid_uv(world_xz);
    let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)) * wave_grid.size;
    return smoothstep(0.0, max(wave_grid.fade * wave_grid.size, 1.0), edge);
}

fn wave_grid_height(world_xz: vec2<f32>) -> f32 {
    if (!wave_grid_live()) {
        return 0.0;
    }
    let uv = wave_grid_uv(world_xz);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 0.0;
    }
    return wave_grid_raw(world_xz) * wave_grid_fade(world_xz) * wave_grid.gain;
}

fn wave_grid_slope(world_xz: vec2<f32>) -> vec2<f32> {
    if (!wave_grid_live()) {
        return vec2<f32>(0.0);
    }
    let step = wave_grid.texel;
    let dx = wave_grid_height(world_xz + vec2<f32>(step, 0.0))
        - wave_grid_height(world_xz - vec2<f32>(step, 0.0));
    let dz = wave_grid_height(world_xz + vec2<f32>(0.0, step))
        - wave_grid_height(world_xz - vec2<f32>(0.0, step));
    return vec2<f32>(dx, dz) / (2.0 * step);
}
