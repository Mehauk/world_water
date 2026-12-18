import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::frag_coord_to_uv;
import bevy_pbr::render::view_transformations::position_ndc_to_world;
@if(VIEW_TRANSMISSION_TEXTURE)
import bevy_pbr::render::mesh_view_bindings::view_transmission_texture;
@if(VIEW_TRANSMISSION_TEXTURE)
import bevy_pbr::render::mesh_view_bindings::view_transmission_sampler;

const DISPERSION_RED: f32 = 0.85;
const DISPERSION_BLUE: f32 = 1.15;

fn refracted_uv(slope: vec2<f32>, strength: f32, view_z: f32) -> vec2<f32> {
    let side = (view.view_from_world * vec4<f32>(slope.x, 0.0, slope.y, 0.0)).xyz;
    return side.xy * strength / sqrt(max(-view_z, 1.0));
}

fn refracted_probe(frag_coord: vec4<f32>, offset: vec2<f32>) -> vec4<f32> {
    var probe = frag_coord;
    let origin = view.viewport.xy;
    let last = view.viewport.xy + view.viewport.zw - vec2<f32>(1.0);
    probe.x = clamp(probe.x + offset.x * view.viewport.z * 0.5, origin.x, last.x);
    probe.y = clamp(probe.y - offset.y * view.viewport.w * 0.5, origin.y, last.y);
    return probe;
}

fn uv_offset(offset: vec2<f32>) -> vec2<f32> {
    return offset * 0.5;
}

fn bed_world_position(probe: vec4<f32>, bed_depth_ndc: f32) -> vec3<f32> {
    let uv = frag_coord_to_uv(probe.xy);
    return position_ndc_to_world(vec3<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, bed_depth_ndc));
}

@if(VIEW_TRANSMISSION_TEXTURE) {
const REFRACT_INSET: vec2<f32> = vec2<f32>(0.001);
fn refracted_scene(uv: vec2<f32>, disp: vec2<f32>) -> vec3<f32> {
    let r = textureSampleLevel(view_transmission_texture, view_transmission_sampler, clamp(uv + disp * DISPERSION_RED, REFRACT_INSET, 1.0 - REFRACT_INSET), 0.0).r;
    let g = textureSampleLevel(view_transmission_texture, view_transmission_sampler, clamp(uv + disp, REFRACT_INSET, 1.0 - REFRACT_INSET), 0.0).g;
    let b = textureSampleLevel(view_transmission_texture, view_transmission_sampler, clamp(uv + disp * DISPERSION_BLUE, REFRACT_INSET, 1.0 - REFRACT_INSET), 0.0).b;
    return vec3<f32>(r, g, b);
}
}
