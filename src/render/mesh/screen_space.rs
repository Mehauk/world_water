use bevy::prelude::Vec3;

pub const SCREEN_SPACE_TILE: u32 = 8;
pub const SCREEN_SPACE_MASK_BIT: u32 = 0x8000_0000;

pub fn screen_space_grid_xy(vertex_id: u32, instance_id: u32) -> (u32, u32) {
    let grid_x = vertex_id / 2 + ((vertex_id & 0x2) >> 1);
    let grid_y = instance_id + (vertex_id & 0x1);
    (grid_x, grid_y)
}

pub fn screen_space_nan_clip(is_valid: bool) -> f32 {
    if is_valid {
        1.0
    } else {
        0.0
    }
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
    use super::*;

    #[test]
    fn grid_formula_matches_the_slide_transcription() {
        let row: Vec<(u32, u32)> = (0..8).map(|v| screen_space_grid_xy(v, 5)).collect();
        assert_eq!(
            row,
            vec![
                (0, 5),
                (0, 6),
                (2, 5),
                (2, 6),
                (2, 5),
                (2, 6),
                (4, 5),
                (4, 6),
            ]
        );
    }

    #[test]
    fn consecutive_vertex_quads_tile_adjacent_columns() {
        let quad_a: Vec<(u32, u32)> = (0..4).map(|v| screen_space_grid_xy(v, 5)).collect();
        let quad_b: Vec<(u32, u32)> = (4..8).map(|v| screen_space_grid_xy(v, 5)).collect();
        assert_eq!(quad_a[2], quad_b[0]);
        assert_eq!(quad_a[3], quad_b[1]);
        assert_eq!(quad_a[0].0 + 2, quad_b[0].0);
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
        assert!(source.contains("vertex_id / 2u + ((vertex_id & 0x2u) >> 1u)"));
        assert!(source.contains("instance_id + (vertex_id & 0x1u)"));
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
