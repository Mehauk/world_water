import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_rg};

@group(constants::MATERIAL_BIND_GROUP) @binding(126)
var<uniform> foam_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(127)
var foam_map: texture_2d<f32>;

fn advected_foam_at(world_xz: vec2<f32>) -> vec2<f32> {
    return field2d_sample_rg(foam_map, foam_field, world_xz);
}
