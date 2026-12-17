import bevy_shader_kit::shaders::sdf::volume::SdfVolume;
import bevy_shader_kit::shaders::sdf::volume::volume_sample_world;
import bevy_shader_kit::shaders::sdf::volume::volume_uvw;
import bevy_shader_kit::shaders::sdf::texture3d::df_sample;

const BODY_HULL_SLOTS: u32 = 4u;
const BODY_HULL_FAR: f32 = 1.0e6;
const OBSTACLE_HULL_SLOTS: u32 = 8u;

@group(constants::MATERIAL_BIND_GROUP) @binding(103)
var<uniform> body_volumes: array<SdfVolume, 4>;

@group(constants::MATERIAL_BIND_GROUP) @binding(104)
var body_sdf: texture_3d<f32>;

@group(constants::MATERIAL_BIND_GROUP) @binding(137)
var<uniform> obstacle_volumes: array<SdfVolume, 8>;

@group(constants::MATERIAL_BIND_GROUP) @binding(138)
var obstacle_sdf: texture_3d<f32>;

fn body_hull_distance(p: vec3<f32>) -> f32 {
    var best: f32 = BODY_HULL_FAR;
    for (var i: u32 = 0u; i < BODY_HULL_SLOTS; i = i + 1u) {
        if (body_volumes[i].resolution.x > 0.0) {
            best = min(best, volume_sample_world(body_volumes[i], body_sdf, p));
        }
    }
    return best;
}

fn obstacle_field_distance(volume: SdfVolume, p: vec3<f32>) -> f32 {
    let uvw = volume_uvw(volume, p);
    if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
        return BODY_HULL_FAR;
    }
    return df_sample(obstacle_sdf, volume.resolution, mix(volume.bounds_min, volume.bounds_max, uvw));
}

fn obstacle_hull_distance(p: vec3<f32>) -> f32 {
    var best: f32 = BODY_HULL_FAR;
    for (var i: u32 = 0u; i < OBSTACLE_HULL_SLOTS; i = i + 1u) {
        if (obstacle_volumes[i].resolution.x > 0.0) {
            best = min(best, obstacle_field_distance(obstacle_volumes[i], p));
        }
    }
    return best;
}
