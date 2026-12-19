import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_rgba};

@group(constants::MATERIAL_BIND_GROUP) @binding(128)
var<uniform> obstacle_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(129)
var obstacle_map: texture_2d<f32>;

fn obstacle_at(world_xz: vec2<f32>) -> vec4<f32> {
    return field2d_sample_rgba(obstacle_map, obstacle_field, world_xz);
}
