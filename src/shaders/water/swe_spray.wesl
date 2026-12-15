import bevy_pbr::render::forward_io::FragmentOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::position_world_to_clip;

struct SweSprayParams {
    size: f32,
    opacity: f32,
    speed_scale: f32,
    pad0: f32,
    sun: vec4<f32>,
    fade: vec2<f32>,
    pad1: f32,
    pad2: f32,
}

@group(1) @binding(0)
var<uniform> spray: SweSprayParams;

@group(1) @binding(1)
var<storage, read> swe_pos: array<vec4<f32>>;

@group(1) @binding(2)
var<storage, read> swe_vel: array<vec4<f32>>;

struct SprayVertexIn {
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
};

struct SprayVertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) disc: vec2<f32>,
    @location(1) light: f32,
};

fn spray_corner(index: u32) -> vec2<f32> {
    if (index == 0u) {
        return vec2<f32>(-1.0, -1.0);
    }
    if (index == 1u) {
        return vec2<f32>(1.0, -1.0);
    }
    if (index == 2u) {
        return vec2<f32>(-1.0, 1.0);
    }
    return vec2<f32>(1.0, 1.0);
}

@vertex
fn vertex(input: SprayVertexIn) -> SprayVertexOut {
    var out: SprayVertexOut;
    let particle = swe_pos[input.instance_index];
    let speed = length(swe_vel[input.instance_index].xyz);
    let right = normalize(vec3<f32>(
        view.world_from_view[0].x,
        view.world_from_view[1].x,
        view.world_from_view[2].x,
    ));
    let up = normalize(vec3<f32>(
        view.world_from_view[0].y,
        view.world_from_view[1].y,
        view.world_from_view[2].y,
    ));
    let corner = spray_corner(input.vertex_index);
    let puff = spray.size * (0.55 + 0.45 * clamp(speed / spray.speed_scale, 0.0, 1.0));
    let world = particle.xyz + right * corner.x * puff + up * corner.y * puff;
    out.position = position_world_to_clip(world);
    out.disc = corner;
    let reach = 1.0 - smoothstep(spray.fade.x, spray.fade.y, distance(world, view.world_position));
    out.light = spray.opacity * reach
        * (0.45 + 0.55 * clamp(speed / spray.speed_scale, 0.0, 1.0));
    return out;
}

@fragment
fn fragment(input: SprayVertexOut) -> FragmentOutput {
    let radius = length(input.disc);
    if (radius >= 1.0) {
        discard;
    }
    let alpha = (1.0 - smoothstep(0.15, 1.0, radius)) * input.light;
    if (alpha <= 0.003) {
        discard;
    }
    let normal = normalize(vec3<f32>(input.disc.x, input.disc.y, 1.3));
    let lit = 0.55 + 0.45 * max(dot(normal, spray.sun.xyz), 0.0);
    return FragmentOutput(vec4<f32>(vec3<f32>(lit) * spray.sun.w, alpha));
}
