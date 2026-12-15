import package::shaders::water::dye::WaterDye;
import package::shaders::water::optics_types::WaterOptics;
import package::shaders::water::caustics::WaterCaustics;

struct WaveSpectrumWeights {
    gerstner: f32,
    fft: f32,
    fbm_amplitude: f32,
    fbm_frequency: f32,
    fbm_speed: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

struct BodyOverrideChannels {
    transparency: f32,
    reflection: f32,
    fresnel_limit: f32,
    roughness_scale: f32,
}

struct WaterBodyMaterial {
    waves: WaveSpectrumWeights,
    overrides: BodyOverrideChannels,
    dye: WaterDye,
    caustics: WaterCaustics,
    optics: WaterOptics,
    reflection_sphere: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(136)
var<storage, read> water_body_materials: array<WaterBodyMaterial>;

fn water_body_material(id: u32) -> WaterBodyMaterial {
    let last = max(arrayLength(&water_body_materials) - 1u, 0u);
    return water_body_materials[min(id, last)];
}

fn water_body_reflection_active(material: WaterBodyMaterial) -> bool {
    return material.reflection_sphere.w > 0.0;
}

fn water_body_reflection_sphere(material: WaterBodyMaterial, fallback: vec4<f32>) -> vec4<f32> {
    return select(fallback, material.reflection_sphere, water_body_reflection_active(material));
}

fn water_body_reflection_enabled(material: WaterBodyMaterial, fallback: f32) -> f32 {
    return select(fallback, 1.0, water_body_reflection_active(material));
}
