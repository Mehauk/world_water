import bevy_pbr::render::mesh_view_bindings::view;
import bevy_shader_kit::shaders::math::normal::tilt_normal;
import package::shaders::water::coast::{
    coast, coast_no_wave, coast_surge, coast_swash, coast_vert_damp, coast_wave,
};
import package::shaders::water::fft::{fft_vertex_displacement, fft_vertex_normal};
import package::shaders::water::flood::{flood_depth_at, flood_fade, flood_surface_y};
import package::shaders::water::terrain::{terrain_height_at, terrain_spill_at};
import package::shaders::water::swell_types::{shore_horiz_damp, shore_vert_damp, swell_normal, swell_offset};
import package::shaders::water::swells::swells;
import package::shaders::water::types::water;
import package::shaders::water::wake::wake_effects;

struct WaterSurfaceShape {
    world: vec3<f32>,
    normal: vec3<f32>,
}

fn water_surface_shape(rest: vec2<f32>) -> WaterSurfaceShape {
    let swell_rest = rest;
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
        wave_normal = fft_vertex_normal(swell_rest, water.time, fft_dist, water.swell_edge_length);
    }
    @if(!WATER_FFT) {
        let swell_atten = 1.0 - smoothstep(32.0, 60.0, length(swell_rest - view.world_position.xz));
        disp = swell_offset(swells, swell_rest, water.time, water.swell_edge_length) * swell_atten;
        wave_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), swell_normal(swells, swell_rest, water.time, water.swell_edge_length), swell_atten));
    }
    let wake = wake_effects(swell_rest, water.time);
    disp = vec3<f32>(disp.x, disp.y + wake.x, disp.z);
    let horiz_damp = shore_horiz_damp(rest_depth);
    disp = vec3<f32>(disp.x * horiz_damp, disp.y, disp.z * horiz_damp);
    let displaced = swell_rest + disp.xz;
    let ground_disp = terrain_height_at(displaced);
    let flood_disp = flood_depth_at(displaced);
    let disp_depth = max(max(water.water_height - ground_disp, 0.0), flood_disp);
    var lap = coast_no_wave();
    @if(WATER_COAST) {
        if (open_coast) {
            lap = coast_wave(swell_rest, water.time, max(water.water_height - ground_rest, flood_rest));
        }
    }
    var vert_damp: f32 = shore_vert_damp(min(rest_depth, disp_depth));
    @if(WATER_COAST) {
        vert_damp = coast_surge(coast_vert_damp(min(rest_depth, disp_depth)), lap);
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
            surface_y = surface_y + coast_swash(lap);
            lap_slope = lap.slope;
        }
    }
    @if(!WATER_COAST) {
        if (ocean_body) {
            surface_y = max(surface_y, flood_surface_y(ground_disp, flood_disp));
        }
    }

    var shape: WaterSurfaceShape;
    shape.world = vec3<f32>(
        swell_rest.x + disp.x * wet,
        surface_y,
        swell_rest.y + disp.z * wet,
    );
    let wet_normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), wave_normal, min(vert_damp, 1.0)));
    shape.normal = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), wet_normal, wet));
    @if(WATER_COAST) {
        shape.normal = tilt_normal(shape.normal, lap_slope);
    }
    return shape;
}
