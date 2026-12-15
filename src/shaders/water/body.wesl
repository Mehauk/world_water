import bevy_shader_kit::shaders::sdf::volume::SdfVolume;
import bevy_shader_kit::shaders::sdf::volume::volume_sample_world;

const BODY_HULL_SLOTS: u32 = 4u;
const BODY_HULL_FAR: f32 = 1.0e6;

@group(constants::MATERIAL_BIND_GROUP) @binding(103)
var<uniform> body_volumes: array<SdfVolume, 4>;

@group(constants::MATERIAL_BIND_GROUP) @binding(104)
var body_sdf: texture_3d<f32>;

fn body_hull_distance(p: vec3<f32>) -> f32 {
    var best: f32 = BODY_HULL_FAR;
    for (var i: u32 = 0u; i < BODY_HULL_SLOTS; i = i + 1u) {
        if (body_volumes[i].resolution.x > 0.0) {
            best = min(best, volume_sample_world(body_volumes[i], body_sdf, p));
        }
    }
    return best;
}
