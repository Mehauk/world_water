struct WaterPrePass {
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_fwd: vec4<f32>,
    size: vec2<u32>,
    viewport: vec2<u32>,
    main_tan: f32,
    wide_tan: f32,
    aspect: f32,
    time: f32,
    fbm_gain: f32,
    texel: f32,
    pad0: f32,
    pad1: f32,
}

@group(0) @binding(0)
var<uniform> wp: WaterPrePass;

@group(0) @binding(1)
var wp_depth: texture_2d<f32>;

@group(0) @binding(2)
var wp_flow: texture_2d<f32>;

@group(0) @binding(3)
var wp_particles: texture_2d<f32>;

@group(0) @binding(4)
var wp_displacement_out: texture_storage_2d<rg16float, write>;

@group(0) @binding(5)
var wp_displacement: texture_2d<f32>;

@group(0) @binding(6)
var wp_normal_out: texture_storage_2d<rgba16float, write>;

fn wp_remap(ndc: vec2<f32>) -> vec2<f32> {
    return ndc * (wp.main_tan / wp.wide_tan) * 0.5 + vec2<f32>(0.5, 0.5);
}

fn wp_hash2(x: i32, y: i32) -> f32 {
    var h = (bitcast<u32>(x) * 0x9E3779B1u) ^ (bitcast<u32>(y) * 0x85EBCA77u);
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h ^ (h >> 13u);
    return f32(h & 0xFFFFu) / 32768.0 - 1.0;
}

fn wp_value_noise(p: vec2<f32>) -> f32 {
    let x0 = floor(p.x);
    let y0 = floor(p.y);
    let fx = p.x - x0;
    let fy = p.y - y0;
    let a = wp_hash2(i32(x0), i32(y0));
    let b = wp_hash2(i32(x0) + 1, i32(y0));
    let c = wp_hash2(i32(x0), i32(y0) + 1);
    let d = wp_hash2(i32(x0) + 1, i32(y0) + 1);
    return (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy;
}

fn wp_fbm(p: vec2<f32>, flow: vec2<f32>, time: f32) -> f32 {
    let advected = p + flow * time;
    var sum = 0.0;
    var amplitude = 0.5;
    var frequency = 1.0;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        sum = sum + amplitude * wp_value_noise(advected * frequency);
        amplitude = amplitude * 0.5;
        frequency = frequency * 2.0;
    }
    return sum;
}

fn wp_flow_texel(world_xy: vec2<f32>) -> vec2<i32> {
    let dims = vec2<i32>(textureDimensions(wp_flow));
    let cell = vec2<i32>(floor(world_xy / wp.texel));
    return vec2<i32>(
        ((cell.x % dims.x) + dims.x) % dims.x,
        ((cell.y % dims.y) + dims.y) % dims.y,
    );
}

@compute @workgroup_size(8, 8)
fn water_prepass_displace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= wp.size.x || gid.y >= wp.size.y) {
        return;
    }
    let cell = vec2<i32>(vec2<u32>(gid.x, gid.y));
    let d = textureLoad(wp_depth, cell, 0).x;
    if (d <= 0.0) {
        textureStore(wp_displacement_out, cell, vec4<f32>(0.0, 0.0, 0.0, 0.0));
        return;
    }
    let ndc = (vec2<f32>(vec2<u32>(gid.x, gid.y)) + vec2<f32>(0.5, 0.5)) / vec2<f32>(wp.size) * 2.0 - vec2<f32>(1.0, 1.0);
    let world = wp.cam_pos.xyz
        + wp.cam_fwd.xyz * d
        + wp.cam_right.xyz * (ndc.x * wp.wide_tan * wp.aspect * d)
        + wp.cam_up.xyz * (ndc.y * wp.wide_tan * d);
    let flow = textureLoad(wp_flow, wp_flow_texel(world.xy), 0).xy;
    let dh = wp.texel;
    let h_here = wp_fbm(world.xy, flow, wp.time);
    let h_east = wp_fbm(world.xy + vec2<f32>(dh, 0.0), flow, wp.time);
    let h_north = wp_fbm(world.xy + vec2<f32>(0.0, dh), flow, wp.time);
    let grad = vec2<f32>(h_east - h_here, h_north - h_here) / dh * wp.fbm_gain;
    let disp = grad + textureLoad(wp_particles, cell, 0).xy;
    textureStore(wp_displacement_out, cell, vec4<f32>(disp, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn water_prepass_normal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= wp.size.x || gid.y >= wp.size.y) {
        return;
    }
    let cell = vec2<i32>(vec2<u32>(gid.x, gid.y));
    let dims = vec2<i32>(vec2<u32>(wp.size.x, wp.size.y));
    let west = textureLoad(wp_displacement, vec2<i32>(max(cell.x - 1, 0), cell.y), 0).xy;
    let east = textureLoad(wp_displacement, vec2<i32>(min(cell.x + 1, dims.x - 1), cell.y), 0).xy;
    let south = textureLoad(wp_displacement, vec2<i32>(cell.x, max(cell.y - 1, 0)), 0).xy;
    let north = textureLoad(wp_displacement, vec2<i32>(cell.x, min(cell.y + 1, dims.y - 1)), 0).xy;
    let g = ((east - west) + (north - south)) * 0.5;
    let normal = normalize(vec3(-g.x, -g.y, 2.0));
    textureStore(wp_normal_out, cell, vec4<f32>(normal, 0.0));
}
