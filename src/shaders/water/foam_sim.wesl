struct FoamSim {
    texel: f32,
    time_step: f32,
    trap_min: f32,
    trap_max: f32,
    trap_scale: f32,
    steep_min: f32,
    steep_max: f32,
    steep_scale: f32,
    diffusion: f32,
    dissipation: f32,
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0)
var<uniform> foam_sim: FoamSim;

@group(0) @binding(1)
var foam_depth: texture_2d<f32>;

@group(0) @binding(2)
var foam_terrain: texture_2d<f32>;

@group(0) @binding(3)
var foam_velocity: texture_2d<f32>;

@group(0) @binding(4)
var foam_field: texture_2d<f32>;

@group(0) @binding(5)
var foam_out: texture_storage_2d<r32float, write>;

fn foam_clamping_func(intensity: f32, minimum: f32, maximum: f32) -> f32 {
    return (min(maximum, intensity) - min(minimum, intensity)) / (maximum - minimum);
}

fn foam_clamp_x(x: i32) -> i32 {
    return clamp(x, 0, i32(foam_sim.width) - 1);
}

fn foam_clamp_y(y: i32) -> i32 {
    return clamp(y, 0, i32(foam_sim.height) - 1);
}

fn foam_eta(coord: vec2<i32>) -> f32 {
    return textureLoad(foam_depth, coord, 0).x + textureLoad(foam_terrain, coord, 0).x;
}

fn foam_sample(p: vec2<f32>) -> f32 {
    let x0 = floor(p.x);
    let y0 = floor(p.y);
    let fx = p.x - x0;
    let fy = p.y - y0;
    let a = textureLoad(foam_field, vec2<i32>(foam_clamp_x(i32(x0)), foam_clamp_y(i32(y0))), 0).x;
    let b = textureLoad(foam_field, vec2<i32>(foam_clamp_x(i32(x0) + 1), foam_clamp_y(i32(y0))), 0).x;
    let c = textureLoad(foam_field, vec2<i32>(foam_clamp_x(i32(x0)), foam_clamp_y(i32(y0) + 1)), 0).x;
    let d = textureLoad(foam_field, vec2<i32>(foam_clamp_x(i32(x0) + 1), foam_clamp_y(i32(y0) + 1)), 0).x;
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

@compute @workgroup_size(8, 8)
fn foam_generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_sim.width || gid.y >= foam_sim.height) {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here = vec2<i32>(gx, gy);
    let flow = textureLoad(foam_velocity, here, 0).xy;
    let north = vec2<i32>(gx, foam_clamp_y(gy + 1));
    let east = vec2<i32>(foam_clamp_x(gx + 1), gy);
    let shear = vec2<f32>(
        textureLoad(foam_velocity, north, 0).x - flow.x,
        textureLoad(foam_velocity, east, 0).y - flow.y,
    );
    let trap = foam_clamping_func(length(shear), foam_sim.trap_min, foam_sim.trap_max)
        * foam_sim.trap_scale;
    let eta11 = foam_eta(here);
    let eta01 = foam_eta(vec2<i32>(foam_clamp_x(gx - 1), gy));
    let eta10 = foam_eta(vec2<i32>(gx, foam_clamp_y(gy - 1)));
    let eta21 = foam_eta(vec2<i32>(foam_clamp_x(gx + 1), gy));
    let eta12 = foam_eta(vec2<i32>(gx, foam_clamp_y(gy + 1)));
    var grad_x = eta11 - eta01;
    if (abs(eta21 - eta11) > abs(eta11 - eta01)) {
        grad_x = eta21 - eta11;
    }
    var grad_y = eta11 - eta10;
    if (abs(eta12 - eta11) > abs(eta11 - eta10)) {
        grad_y = eta12 - eta11;
    }
    let over_dx = 1.0 / foam_sim.texel;
    let steep = foam_clamping_func(
        length(vec2<f32>(over_dx * grad_x, over_dx * grad_y)),
        foam_sim.steep_min,
        foam_sim.steep_max,
    ) * foam_sim.steep_scale;
    let value = clamp(textureLoad(foam_field, here, 0).x + trap + steep, 0.0, 1.0);
    textureStore(foam_out, here, vec4<f32>(value, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn foam_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_sim.width || gid.y >= foam_sim.height) {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here = vec2<i32>(gx, gy);
    let value = textureLoad(foam_field, here, 0).x;
    let west = textureLoad(foam_field, vec2<i32>(foam_clamp_x(gx - 1), gy), 0).x;
    let east = textureLoad(foam_field, vec2<i32>(foam_clamp_x(gx + 1), gy), 0).x;
    let south = textureLoad(foam_field, vec2<i32>(gx, foam_clamp_y(gy - 1)), 0).x;
    let north = textureLoad(foam_field, vec2<i32>(gx, foam_clamp_y(gy + 1)), 0).x;
    let laplacian = west + east + south + north - 4.0 * value;
    let next = clamp(value + foam_sim.diffusion * laplacian - foam_sim.dissipation * value, 0.0, 1.0);
    textureStore(foam_out, here, vec4<f32>(next, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn foam_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= foam_sim.width || gid.y >= foam_sim.height) {
        return;
    }
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    let here = vec2<i32>(gx, gy);
    let flow = textureLoad(foam_velocity, here, 0).xy;
    let back = vec2<f32>(here) - (foam_sim.time_step / foam_sim.texel) * flow;
    let value = foam_sample(back);
    textureStore(foam_out, here, vec4<f32>(value, 0.0, 0.0, 0.0));
}
