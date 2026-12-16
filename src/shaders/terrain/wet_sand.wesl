import bevy_pbr::render::forward_io::{VertexOutput, FragmentOutput};
import bevy_pbr::render::pbr_fragment::pbr_input_from_standard_material;
import bevy_pbr::render::pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing};
import package::shaders::water::coast::{coast_backwash_foam, coast_cliff_foam, coast_wave};
import package::shaders::water::flood::{flood_depth_at, flood_fade};
import package::shaders::water::swe_grid::swe_foam_at;
import package::shaders::water::terrain::terrain_height_at;

struct TerrainWet {
    water_height: f32,
    wetness_height: f32,
    time: f32,
    pad: f32,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(121)
var<uniform> wet: TerrainWet;

const WET_FEATHER: f32 = 0.35;
const WET_DARKEN: f32 = 0.44;
const WET_ROUGHNESS: f32 = 0.06;
const WET_REFLECTANCE: f32 = 0.65;
const SAND_HEIGHT: f32 = 3.0;
const SAND_BAND: f32 = 2.5;
const SAND_ALBEDO: vec3<f32> = vec3<f32>(0.76, 0.68, 0.50);
const FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.93, 0.96, 0.97);
const FOAM_GAIN: f32 = 0.85;
const FOAM_MAX: f32 = 0.72;

fn terrain_wetness(ground: f32, depth: f32, water_height: f32, wetness_height: f32) -> f32 {
    let level = max(water_height, wetness_height);
    let soaked = 1.0 - smoothstep(level, level + WET_FEATHER, ground);
    return clamp(max(soaked, flood_fade(depth)), 0.0, 1.0);
}

@fragment
fn fragment(in: VertexOutput) -> FragmentOutput {
    var out: FragmentOutput;
    var pbr_input = pbr_input_from_standard_material(in, true);
    let ground = terrain_height_at(pbr_input.world_position.xz);
    let wetness = terrain_wetness(
        ground,
        flood_depth_at(pbr_input.world_position.xz),
        wet.water_height,
        wet.wetness_height,
    );
    let sand = 1.0 - smoothstep(SAND_HEIGHT, SAND_HEIGHT + SAND_BAND, ground);
    var aerated = swe_foam_at(pbr_input.world_position.xz);
    if (wetness > 0.0) {
        let lap = coast_wave(
            pbr_input.world_position.xz,
            wet.time,
            wet.water_height - ground,
        );
        aerated = max(aerated, coast_backwash_foam(lap, pbr_input.world_position.xz));
        aerated = max(aerated, coast_cliff_foam(lap, pbr_input.world_position.xz));
    }
    let foam = (1.0 - exp(-aerated * FOAM_GAIN)) * FOAM_MAX * wetness;
    let soaked = mix(pbr_input.material.base_color.rgb, SAND_ALBEDO, sand)
        * mix(vec3<f32>(1.0), vec3<f32>(WET_DARKEN), wetness);
    pbr_input.material.base_color = vec4<f32>(
        mix(soaked, FOAM_ALBEDO, foam),
        pbr_input.material.base_color.a,
    );
    pbr_input.material.perceptual_roughness = mix(
        mix(pbr_input.material.perceptual_roughness, WET_ROUGHNESS, wetness),
        1.0,
        foam,
    );
    pbr_input.material.reflectance =
        mix(pbr_input.material.reflectance, vec3<f32>(WET_REFLECTANCE), wetness);
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
