import bevy_pbr::render::forward_io::VertexOutput;
import package::shaders::water::coast::coast;
import package::shaders::water::ocean_depth::ocean_depth_at;
import package::shaders::water::terrain::terrain_spill_at;
import package::shaders::water::types::water;

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let p = in.world_position.xyz;
    let ocean_body = water.ocean_body > 0.5;
    @if(WATER_COAST) {
        let open_coast = ocean_body && terrain_spill_at(p.xz) <= water.water_height + coast.swash_reach;
        if (ocean_body && !open_coast && ocean_depth_at(p.xz) <= 0.0) {
            discard;
        }
    }
    @if(!WATER_COAST) {
        if (ocean_body && ocean_depth_at(p.xz) <= 0.0) {
            discard;
        }
    }
    return vec4<f32>(in.position.z, select(-1.0, 1.0, front), 0.0, 1.0);
}
