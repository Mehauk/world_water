import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing};
import package::shaders::water::wetness::{apply_wet_pbr};

struct RockWet {
    water_height: f32,
    still_level: f32,
    tide_gain: f32,
    creep: f32,
    splash_reach: f32,
    feather: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(130)
var<uniform> wet: RockWet;

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    var pbr_input = pbr_input_from_standard_material(in, true);
    let level = wet.water_height + wet.creep + wet.splash_reach;
    let wetness = 1.0 - smoothstep(level, level + wet.feather, pbr_input.world_position.y);
    let wet_pbr = apply_wet_pbr(
        pbr_input.material.base_color,
        pbr_input.material.perceptual_roughness,
        pbr_input.material.reflectance,
        wetness,
    );
    pbr_input.material.base_color = wet_pbr.base_color;
    pbr_input.material.perceptual_roughness = wet_pbr.perceptual_roughness;
    pbr_input.material.reflectance = wet_pbr.reflectance;
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
