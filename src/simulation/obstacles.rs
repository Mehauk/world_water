use bevy::prelude::*;
use bevy_shader_kit::SdfVolume;

pub const OBSTACLE_TEXEL: f32 = 0.2;
pub const OBSTACLE_BAND: f32 = 0.7;
pub const OBSTACLE_MARGIN: f32 = 0.3;
pub const OBSTACLE_GAP: f32 = 0.8;
pub const OBSTACLE_TRI_MARGIN: f32 = 0.5;

pub struct ObstacleBody {
    pub water: f32,
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
}

pub struct ObstacleAtlas {
    pub resolution: UVec3,
    pub size: Vec3,
    pub bake_volume: SdfVolume,
    pub volumes: Vec<SdfVolume>,
    pub vertices: Vec<Vec3>,
    pub indices: Vec<u32>,
}

fn bounds_of(vertices: &[Vec3]) -> (Vec3, Vec3) {
    let min = vertices
        .iter()
        .fold(Vec3::splat(f32::MAX), |acc, v| acc.min(*v));
    let max = vertices
        .iter()
        .fold(Vec3::splat(f32::MIN), |acc, v| acc.max(*v));
    (min, max)
}

fn slot_size(min: Vec3, max: Vec3) -> Vec3 {
    vec3(
        (max.x - min.x + 2.0 * OBSTACLE_MARGIN).max(OBSTACLE_TEXEL),
        2.0 * OBSTACLE_BAND,
        (max.z - min.z + 2.0 * OBSTACLE_MARGIN).max(OBSTACLE_TEXEL),
    )
}

fn pack_slots(sizes: &[Vec3]) -> (Vec<Vec2>, Vec3) {
    let area: f32 = sizes.iter().map(|size| size.x * size.z).sum();
    let widest = sizes.iter().map(|size| size.x).fold(0.0f32, f32::max);
    let width = widest.max(area.sqrt());
    let mut slots = Vec::with_capacity(sizes.len());
    let mut cursor_x = 0.0f32;
    let mut shelf_z = 0.0f32;
    let mut shelf_depth = 0.0f32;
    let mut span_x = 0.0f32;
    for size in sizes {
        if cursor_x > 0.0 && cursor_x + size.x > width {
            shelf_z += shelf_depth + OBSTACLE_GAP;
            shelf_depth = 0.0;
            cursor_x = 0.0;
        }
        slots.push(vec2(cursor_x, shelf_z));
        cursor_x += size.x + OBSTACLE_GAP;
        shelf_depth = shelf_depth.max(size.z);
        span_x = span_x.max(cursor_x - OBSTACLE_GAP);
    }
    let span = vec3(span_x, 2.0 * OBSTACLE_BAND, shelf_z + shelf_depth);
    (slots, span.max(Vec3::splat(OBSTACLE_TEXEL)))
}

fn bake_band(size: Vec3) -> (f32, f32) {
    (-OBSTACLE_TRI_MARGIN, size.y + OBSTACLE_TRI_MARGIN)
}

pub fn build_obstacle_atlas(bodies: &[ObstacleBody]) -> ObstacleAtlas {
    let bounds: Vec<(Vec3, Vec3)> = bodies
        .iter()
        .map(|body| bounds_of(&body.vertices))
        .collect();
    let sizes: Vec<Vec3> = bounds
        .iter()
        .map(|(min, max)| slot_size(*min, *max))
        .collect();
    let (slots, span) = pack_slots(&sizes);
    let resolution = UVec3::new(
        (span.x / OBSTACLE_TEXEL).ceil() as u32,
        (span.y / OBSTACLE_TEXEL).ceil() as u32,
        (span.z / OBSTACLE_TEXEL).ceil() as u32,
    );
    let size = resolution.as_vec3() * Vec3::splat(OBSTACLE_TEXEL);
    let to_uv = Vec3::new(1.0 / size.x, 1.0 / size.y, 1.0 / size.z);
    let uv_from_metres = Mat4::from_scale_rotation_translation(to_uv, Quat::IDENTITY, Vec3::ZERO);
    let mut volumes = Vec::with_capacity(bodies.len());
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for (index, body) in bodies.iter().enumerate() {
        let (min, _) = bounds[index];
        let slot = slots[index];
        let offset = vec3(
            slot.x - min.x + OBSTACLE_MARGIN,
            OBSTACLE_BAND - body.water,
            slot.y - min.z + OBSTACLE_MARGIN,
        );
        let (band_low, band_high) = bake_band(size);
        for triangle in body.indices.chunks(3) {
            if !triangle.iter().any(|vertex| {
                let y = body.vertices[*vertex as usize].y + offset.y;
                (band_low..=band_high).contains(&y)
            }) {
                continue;
            }
            let base = vertices.len() as u32;
            for vertex in triangle {
                vertices.push(body.vertices[*vertex as usize] + offset);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        let corner = vec3(slot.x, 0.0, slot.y);
        volumes.push(SdfVolume::from_bounds(
            corner * to_uv,
            (corner + sizes[index]) * to_uv,
            resolution.as_vec3(),
        ));
        let volume = volumes.last_mut().expect("the volume was just pushed");
        volume.field_from_world = uv_from_metres * Mat4::from_translation(offset);
    }
    ObstacleAtlas {
        resolution,
        size,
        bake_volume: SdfVolume::from_bounds(Vec3::ZERO, size, resolution.as_vec3()),
        volumes,
        vertices,
        indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_body(at: Vec3, water: f32, half: Vec3) -> ObstacleBody {
        let mut vertices = Vec::new();
        for x in [at.x - half.x, at.x + half.x] {
            for y in [at.y - half.y, at.y + half.y] {
                for z in [at.z - half.z, at.z + half.z] {
                    vertices.push(vec3(x, y, z));
                }
            }
        }
        let indices = (0..12).flat_map(|face| [0, 1, 2].map(|k| (face * 3 + k) % 8)).collect();
        ObstacleBody {
            water,
            vertices,
            indices,
        }
    }

    fn uvw_of(volume: &SdfVolume, world: Vec3) -> Vec3 {
        let p = volume.field_from_world * world.extend(1.0);
        (p.xyz() - volume.bounds_min) * volume.inv_bounds_size
    }

    #[test]
    fn every_texel_of_the_atlas_is_one_obstacle_metre() {
        let atlas = build_obstacle_atlas(&[box_body(vec3(0.0, 0.0, 0.0), 0.0, Vec3::splat(1.0))]);
        assert_eq!(atlas.size, atlas.resolution.as_vec3() * Vec3::splat(OBSTACLE_TEXEL));
    }

    #[test]
    fn the_bake_volume_spans_the_whole_atlas() {
        let atlas = build_obstacle_atlas(&[
            box_body(vec3(0.0, 0.0, 0.0), 0.0, Vec3::splat(1.0)),
            box_body(vec3(9.0, 0.0, 4.0), 0.0, Vec3::splat(0.5)),
        ]);
        assert_eq!(atlas.bake_volume.bounds_min, Vec3::ZERO);
        assert_eq!(atlas.bake_volume.bounds_max, atlas.size);
        assert_eq!(atlas.bake_volume.resolution, atlas.resolution.as_vec3());
        assert_eq!(atlas.bake_volume.field_from_world, Mat4::IDENTITY);
    }

    #[test]
    fn a_rocks_footprint_centre_lands_at_the_middle_of_its_sub_box() {
        let rock = vec3(-203.0, -1.4, 26.0);
        let atlas = build_obstacle_atlas(&[box_body(rock, 0.0, vec3(1.2, 2.0, 0.9))]);
        let uvw = uvw_of(&atlas.volumes[0], rock);
        assert!(
            (uvw.xz() - Vec2::splat(0.5)).abs().max_element() < 1.0e-4,
            "the rock centre must map to the sub box centre, got {uvw:?}"
        );
    }

    #[test]
    fn the_waterline_lands_at_the_middle_of_the_band() {
        let atlas = build_obstacle_atlas(&[box_body(Vec3::ZERO, 5.5, Vec3::splat(1.0))]);
        let uvw = uvw_of(&atlas.volumes[0], vec3(0.0, 5.5, 0.0));
        assert!((uvw.y - 0.5).abs() < 1.0e-4);
    }

    #[test]
    fn a_point_outside_a_roots_footprint_falls_outside_its_sub_box() {
        let atlas = build_obstacle_atlas(&[
            box_body(Vec3::ZERO, 0.0, Vec3::splat(1.0)),
            box_body(vec3(20.0, 0.0, 0.0), 0.0, Vec3::splat(1.0)),
        ]);
        let far = uvw_of(&atlas.volumes[0], vec3(20.0, 0.0, 0.0));
        assert!(
            far.x > 1.0 || far.x < 0.0,
            "a distant rock must not borrow its neighbour's sub box: {far:?}"
        );
    }

    #[test]
    fn sub_boxes_keep_a_gap_wider_than_the_foam_band() {
        let atlas = build_obstacle_atlas(&[
            box_body(Vec3::ZERO, 0.0, Vec3::splat(1.0)),
            box_body(vec3(4.0, 0.0, 0.0), 0.0, Vec3::splat(1.0)),
            box_body(vec3(8.0, 0.0, 0.0), 0.0, Vec3::splat(1.0)),
        ]);
        for (left, right) in atlas.volumes.iter().zip(atlas.volumes.iter().skip(1)) {
            let apart = (right.bounds_min - left.bounds_max).min(Vec3::splat(0.0));
            let gap = (right.bounds_min - left.bounds_max).max(Vec3::ZERO);
            let separation = if gap.z > 0.0 {
                gap.z * atlas.size.z
            } else {
                gap.x * atlas.size.x
            };
            assert!(
                separation > 2.0 * OBSTACLE_MARGIN,
                "sub boxes must not touch: {left:?} {right:?} {apart:?}"
            );
        }
    }

    #[test]
    fn triangles_far_from_the_waterline_never_reach_the_bake() {
        let mut body = box_body(Vec3::ZERO, 0.0, Vec3::splat(1.0));
        body.vertices = body
            .vertices
            .iter()
            .map(|v| vec3(v.x, v.y + 6.0, v.z))
            .collect();
        let atlas = build_obstacle_atlas(&[body]);
        assert!(atlas.indices.is_empty(), "dry peaks bake nothing");
    }

    #[test]
    fn the_bake_band_follows_the_waterline_not_the_origin() {
        let atlas = build_obstacle_atlas(&[box_body(vec3(0.0, 5.5, 0.0), 5.5, Vec3::splat(0.4))]);
        assert!(
            !atlas.indices.is_empty(),
            "a lake rock must bake its own waterline ring"
        );
        let (min, max) = bounds_of(&atlas.vertices);
        assert!(
            min.y >= -OBSTACLE_TRI_MARGIN && max.y <= atlas.size.y + OBSTACLE_TRI_MARGIN,
            "the ring must land inside the band, got {min:?}..{max:?}"
        );
    }

    #[test]
    fn the_baked_geometry_is_the_world_mesh_translated_into_its_slot() {
        let rock = vec3(-191.0, 0.1, 20.0);
        let atlas = build_obstacle_atlas(&[box_body(rock, 0.0, Vec3::splat(0.5))]);
        let (min, max) = bounds_of(&atlas.vertices);
        let slot_min = atlas.volumes[0].bounds_min * atlas.size + Vec3::splat(OBSTACLE_MARGIN);
        assert!(
            (min.xz() - slot_min.xz()).abs().max_element() < 1.0e-4,
            "the mesh must sit inside its sub box, got {min:?} against {slot_min:?}"
        );
        assert!(min.y > -OBSTACLE_TRI_MARGIN);
        assert!(max.y <= atlas.size.y + OBSTACLE_TRI_MARGIN + 1.0e-4);
    }
}
