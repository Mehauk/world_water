import bevy_pbr::render::{
    mesh_bindings::mesh,
    mesh_functions,
    mesh_view_bindings::view,
    skinning,
    morph::{morph_position, morph_normal, morph_tangent},
    forward_io::{Vertex, UncompressedVertex, VertexOutput, decompress_vertex},
    view_transformations::position_world_to_clip,
};
import bevy_shader_kit::shaders::math::normal::tilt_normal;
import package::shaders::water::coast::{coast, coast_swash, coast_vert_damp, coast_wave};
import package::shaders::water::fft::{fft_vertex_displacement, fft_vertex_normal};
import package::shaders::water::flood::{flood_depth_at, flood_fade, flood_surface_y};
import package::shaders::water::terrain::{terrain_height_at, terrain_spill_at};
import package::shaders::water::swell_types::{shore_horiz_damp, shore_vert_damp, swell_normal, swell_offset};
import package::shaders::water::swells::swells;
import package::shaders::water::types::water;
import package::shaders::water::wake::wake_effects;

@if(MORPH_TARGETS)
fn morph_vertex(vertex_in: UncompressedVertex, instance_index: u32) -> UncompressedVertex {
    var vertex = vertex_in;
    let first_vertex = mesh[instance_index].first_vertex_index;
    let vertex_index = vertex.index - first_vertex;
    let morph_descriptor_index = mesh[instance_index].morph_descriptor_index;

    let weight_count = package::render::morph::layer_count(morph_descriptor_index);
    for (var i: u32 = 0u; i < weight_count; i ++) {
        let weight = package::render::morph::weight_at(i, morph_descriptor_index);
        if weight == 0.0 {
            continue;
        }
        vertex.position += weight * morph_position(vertex_index, i, morph_descriptor_index);
        @if(VERTEX_NORMALS)
        vertex.normal += weight * morph_normal(vertex_index, i, morph_descriptor_index);
        @if(VERTEX_TANGENTS)
        vertex.tangent += vec4(weight * morph_tangent(vertex_index, i, morph_descriptor_index), 0.0);
    }
    return vertex;
}

@vertex
fn vertex(vertex_no_morph: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let uncompressed_vertex_no_morph = decompress_vertex(vertex_no_morph, vertex_no_morph.instance_index);
@if(MORPH_TARGETS)
    var vertex = morph_vertex(uncompressed_vertex_no_morph, vertex_no_morph.instance_index);
@else
    var vertex = uncompressed_vertex_no_morph;

    let mesh_world_from_local = mesh_functions::get_world_from_local(vertex_no_morph.instance_index);

@if(SKINNED)
    var world_from_local = skinning::skin_model(
        vertex.joint_indices,
        vertex.joint_weights,
        vertex_no_morph.instance_index
    );
@else
    var world_from_local = mesh_world_from_local;

@if(VERTEX_NORMALS && SKINNED)
    out.world_normal = skinning::skin_normals(world_from_local, vertex.normal);
@if(VERTEX_NORMALS && !SKINNED)
    out.world_normal = mesh_functions::mesh_normal_local_to_world(
        vertex.normal,
        vertex_no_morph.instance_index
    );

@if(VERTEX_POSITIONS) {
    out.world_position = mesh_functions::mesh_position_local_to_world(world_from_local, vec4<f32>(vertex.position, 1.0));
    let swell_rest = out.world_position.xz;
    let ground_rest = terrain_height_at(swell_rest);
    let flood_rest = flood_depth_at(swell_rest);
    let ocean_body = water.ocean_body > 0.5;
    var open_coast = false;
    @if(WATER_COAST) {
        open_coast = ocean_body && terrain_spill_at(swell_rest) <= water.water_height + coast.swash_reach;
    }
    var base_surface = water.water_height;
    if (ocean_body && !open_coast) {
        let flood_surface = flood_surface_y(ground_rest, flood_rest);
        base_surface = select(flood_surface, min(flood_surface, water.water_height), flood_rest <= 0.0);
    }
    let rest_depth = max(max(water.water_height - ground_rest, 0.0), flood_rest);
    var disp = vec3<f32>(0.0);
    var wave_normal = vec3<f32>(0.0, 1.0, 0.0);
    @if(WATER_FFT) {
        let fft_dist = length(swell_rest - view.world_position.xz);
        disp = fft_vertex_displacement(swell_rest, water.time, fft_dist, water.swell_edge_length);
        @if(VERTEX_NORMALS && !SKINNED) {
            wave_normal = fft_vertex_normal(swell_rest, water.time, fft_dist, water.swell_edge_length);
        }
    }
    @if(!WATER_FFT) {
        let swell_atten = 1.0 - smoothstep(32.0, 60.0, length(swell_rest - view.world_position.xz));
        disp = swell_offset(swells, swell_rest, water.time, water.swell_edge_length) * swell_atten;
        @if(VERTEX_NORMALS && !SKINNED) {
            wave_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), swell_normal(swells, swell_rest, water.time, water.swell_edge_length), swell_atten));
        }
    }
    let wake = wake_effects(swell_rest, water.time);
    disp = vec3<f32>(disp.x, disp.y + wake.x, disp.z);
    let horiz_damp = shore_horiz_damp(rest_depth);
    disp = vec3<f32>(disp.x * horiz_damp, disp.y, disp.z * horiz_damp);
    let displaced = swell_rest + disp.xz;
    let ground_disp = terrain_height_at(displaced);
    let flood_disp = flood_depth_at(displaced);
    let disp_depth = max(max(water.water_height - ground_disp, 0.0), flood_disp);
    var vert_damp: f32 = shore_vert_damp(min(rest_depth, disp_depth));
    @if(WATER_COAST) {
        vert_damp = coast_vert_damp(min(rest_depth, disp_depth));
    }
    disp = vec3<f32>(disp.x, disp.y * vert_damp, disp.z);
    var wet_depth = flood_rest;
    @if(WATER_COAST) {
        wet_depth = max(wet_depth, water.water_height - ground_rest);
    }
    if (!ocean_body) {
        wet_depth = max(wet_depth, water.water_height - ground_rest);
    }
    var wet: f32 = flood_fade(wet_depth);
    var surface_y = base_surface + disp.y;
    var lap_slope = vec2<f32>(0.0);
    @if(WATER_COAST) {
        if (open_coast) {
            let lap = coast_wave(swell_rest, water.time, max(water.water_height - ground_rest, flood_rest));
            surface_y = surface_y + coast_swash(lap);
            lap_slope = lap.slope;
        }
    }
    @if(!WATER_COAST) {
        if (ocean_body) {
            surface_y = max(surface_y, flood_surface_y(ground_disp, flood_disp));
        }
    }
    out.world_position = vec4<f32>(
        out.world_position.x + disp.x * wet,
        surface_y,
        out.world_position.z + disp.z * wet,
        out.world_position.w,
    );
    @if(VERTEX_UVS_A)
        out.uv = swell_rest;
    @if(VERTEX_NORMALS && !SKINNED) {
        let wet_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), wave_normal, vert_damp));
        out.world_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), wet_normal, wet));
        @if(WATER_COAST) {
            out.world_normal = tilt_normal(out.world_normal, lap_slope);
        }
    }
    out.position = position_world_to_clip(out.world_position.xyz);
}

@if(VERTEX_UVS_B)
    out.uv_b = vertex.uv_b;

@if(VERTEX_TANGENTS)
    out.world_tangent = mesh_functions::mesh_tangent_local_to_world(
        world_from_local,
        vertex.tangent,
        vertex_no_morph.instance_index
    );

@if(VERTEX_COLORS)
    out.color = vertex.color;

@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex_no_morph.instance_index;

@if(VISIBILITY_RANGE_DITHER)
    out.visibility_range_dither = mesh_functions::get_visibility_range_dither_level(
        vertex_no_morph.instance_index, mesh_world_from_local[3]);

    return out;
}
