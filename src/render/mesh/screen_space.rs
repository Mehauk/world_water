use bevy::prelude::Vec3;

pub const SCREEN_SPACE_TILE: u32 = 8;
pub const SCREEN_SPACE_MASK_BIT: u32 = 0x8000_0000;

pub fn screen_space_grid_xy(vertex_id: u32, instance_id: u32) -> (u32, u32) {
    let quad = vertex_id / 6;
    let corner = vertex_id % 6;
    let tri = corner / 3;
    let s = corner % 3;
    let x_first = u32::from(s != 0);
    let y_first = u32::from(s == 2);
    let x_second = u32::from(s == 1);
    let y_second = u32::from(s >= 1);
    let grid_x = quad + if tri == 1 { x_second } else { x_first };
    let grid_y = instance_id + if tri == 1 { y_second } else { y_first };
    (grid_x, grid_y)
}

pub fn screen_space_nan_clip(is_valid: bool) -> f32 {
    if is_valid { 1.0 } else { 0.0 }
}

pub fn screen_space_apply_clip(world_pos: Vec3, is_valid: bool) -> Vec3 {
    if is_valid {
        world_pos
    } else {
        Vec3::splat(f32::NAN)
    }
}

pub fn categorize_tiles(mask: &[u32], width: u32, height: u32) -> Vec<bool> {
    assert_eq!(mask.len(), (width * height) as usize);
    let tiles_x = width.div_ceil(SCREEN_SPACE_TILE);
    let tiles_y = height.div_ceil(SCREEN_SPACE_TILE);
    let mut tiles = vec![false; (tiles_x * tiles_y) as usize];
    for y in 0..height {
        for x in 0..width {
            if mask[(y * width + x) as usize] & SCREEN_SPACE_MASK_BIT != 0 {
                let tile_x = x / SCREEN_SPACE_TILE;
                let tile_y = y / SCREEN_SPACE_TILE;
                tiles[(tile_y * tiles_x + tile_x) as usize] = true;
            }
        }
    }
    tiles
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::*;

    fn quad_vertices(quad: u32, row: u32) -> [(u32, u32); 6] {
        let mut verts = [(0u32, 0u32); 6];
        for i in 0..6u32 {
            verts[i as usize] = screen_space_grid_xy(quad * 6 + i, row);
        }
        verts
    }

    #[test]
    fn each_quad_is_two_triangles_over_its_four_corners() {
        for row in 0..3 {
            for quad in 0..5 {
                let v = quad_vertices(quad, row);
                let corners: BTreeSet<(u32, u32)> = v.iter().copied().collect();
                assert_eq!(corners.len(), 4, "quad ({quad}, {row}) reuses a corner");
                for t in 0..2 {
                    let a = v[t * 3];
                    let b = v[t * 3 + 1];
                    let c = v[t * 3 + 2];
                    assert!(
                        a != b && b != c && a != c,
                        "degenerate triangle in quad ({quad}, {row})"
                    );
                    assert_eq!(a.0.min(b.0.min(c.0)), quad);
                    assert_eq!(a.0.max(b.0.max(c.0)), quad + 1);
                    assert_eq!(a.1.min(b.1.min(c.1)), row);
                    assert_eq!(a.1.max(b.1.max(c.1)), row + 1);
                }
            }
        }
    }

    #[test]
    fn the_grid_covers_every_cell_exactly_once() {
        let quads = 5;
        let rows = 3;
        let mut cells: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut points: BTreeSet<(u32, u32)> = BTreeSet::new();
        for row in 0..rows {
            for quad in 0..quads {
                for p in quad_vertices(quad, row) {
                    assert!(p.0 >= quad && p.0 <= quad + 1);
                    assert!(p.1 >= row && p.1 <= row + 1);
                    points.insert(p);
                }
                *cells.entry((quad, row)).or_default() += 1;
            }
        }
        assert_eq!(cells.len(), (quads * rows) as usize);
        assert!(cells.values().all(|n| *n == 1));
        for y in 0..=rows {
            for x in 0..=quads {
                assert!(points.contains(&(x, y)), "({x}, {y}) is missing");
            }
        }
        assert_eq!(points.len(), ((quads + 1) * (rows + 1)) as usize);
    }

    #[test]
    fn consecutive_vertex_quads_share_their_edge() {
        let quad_a = quad_vertices(0, 5);
        let quad_b = quad_vertices(1, 5);
        assert!(quad_a.contains(&(1, 5)) && quad_a.contains(&(1, 6)));
        assert!(quad_b.contains(&(1, 5)) && quad_b.contains(&(1, 6)));
    }

    #[test]
    fn invalid_positions_collapse_to_nan() {
        let kept = screen_space_apply_clip(Vec3::new(1.0, 2.0, 3.0), true);
        assert_eq!(kept, Vec3::new(1.0, 2.0, 3.0));
        let clipped = screen_space_apply_clip(Vec3::new(1.0, 2.0, 3.0), false);
        assert!(clipped.x.is_nan() && clipped.y.is_nan() && clipped.z.is_nan());
    }

    #[test]
    fn the_shader_mirrors_the_grid_math() {
        let source = include_str!("../../shaders/water/screen_space_grid.wesl");
        assert!(source.contains("vertex_id / 6u"));
        assert!(source.contains("vertex_id % 6u"));
        assert!(source.contains("select(1u, 0u, s == 0u)"));
        assert!(source.contains("select(0u, 1u, s == 2u)"));
        assert!(source.contains("select(0u, 1u, s == 1u)"));
        assert!(source.contains("select(0u, 1u, s >= 1u)"));
        assert!(source.contains(&format!("const SS_TILE: u32 = {SCREEN_SPACE_TILE}u;")));
        assert!(source.contains("const SS_MASK_BIT: u32 = 0x80000000u;"));
    }

    #[test]
    fn tile_categorization_finds_only_masked_tiles() {
        let width = 16;
        let height = 16;
        let mut mask = vec![0u32; (width * height) as usize];
        mask[(9 * width + 9) as usize] = SCREEN_SPACE_MASK_BIT | 42;
        let tiles = categorize_tiles(&mask, width, height);
        assert_eq!(tiles.len(), 4);
        assert_eq!(tiles, vec![false, false, false, true]);
    }
}
