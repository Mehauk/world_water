import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_r};

const OCEAN_FEATHER_DEPTH: f32 = 0.05;
const OCEAN_HIDE_DEPTH: f32 = 0.05;

@group(constants::MATERIAL_BIND_GROUP) @binding(117)
var<uniform> ocean_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(116)
var ocean_depth_map: texture_2d<f32>;

fn ocean_depth_at(world_xz: vec2<f32>) -> f32 {
    return field2d_sample_r(ocean_depth_map, ocean_field, world_xz);
}

fn ocean_fade(depth: f32) -> f32 {
    return smoothstep(0.0, OCEAN_FEATHER_DEPTH, depth);
}

fn ocean_surface_y(ground: f32, depth: f32) -> f32 {
    return ground + depth - OCEAN_HIDE_DEPTH * (1.0 - ocean_fade(depth));
}
