import bevy_pbr::render::mesh_view_bindings::view;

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
