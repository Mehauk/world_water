import bevy_shader_kit::shaders::math::field2d::{WorldField, field2d_sample_r};
import package::shaders::water::swe_grid::swe_depth_at;

const FLOOD_FEATHER_DEPTH: f32 = 0.05;
const FLOOD_HIDE_DEPTH: f32 = 0.05;

@group(constants::MATERIAL_BIND_GROUP) @binding(117)
var<uniform> flood_field: WorldField;

@group(constants::MATERIAL_BIND_GROUP) @binding(116)
var flood_depth_map: texture_2d<f32>;

fn flood_depth_at(world_xz: vec2<f32>) -> f32 {
    return field2d_sample_r(flood_depth_map, flood_field, world_xz) + swe_depth_at(world_xz);
}

fn flood_fade(depth: f32) -> f32 {
    return smoothstep(0.0, FLOOD_FEATHER_DEPTH, depth);
}

fn flood_surface_y(ground: f32, depth: f32) -> f32 {
    return ground + depth - FLOOD_HIDE_DEPTH * (1.0 - flood_fade(depth));
}
