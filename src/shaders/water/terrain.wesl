import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_min_g, field2d_sample_r};

@group(constants::MATERIAL_BIND_GROUP) @binding(114)
var<uniform> terrain_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(115)
var terrain_height_map: texture_2d<f32>;

fn terrain_height_at(world_xz: vec2<f32>) -> f32 {
    return field2d_sample_r(terrain_height_map, terrain_field, world_xz);
}

fn terrain_spill_at(world_xz: vec2<f32>) -> f32 {
    return field2d_min_g(terrain_height_map, terrain_field, world_xz);
}

fn terrain_gradient_at(world_xz: vec2<f32>) -> vec2<f32> {
    let size = vec2<f32>(textureDimensions(terrain_height_map));
    let texel = vec2<f32>(1.0 / (terrain_field.inv_size.x * size.x), 1.0 / (terrain_field.inv_size.y * size.y));
    let step = texel * 0.5;
    let dh = vec2<f32>(
        terrain_height_at(world_xz + vec2<f32>(step.x, 0.0)) - terrain_height_at(world_xz - vec2<f32>(step.x, 0.0)),
        terrain_height_at(world_xz + vec2<f32>(0.0, step.y)) - terrain_height_at(world_xz - vec2<f32>(0.0, step.y)),
    );
    return dh / (2.0 * step);
}
