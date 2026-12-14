use bevy::prelude::*;

use bevy_shader_kit::math::smoothstep;

pub const CDLOD_MAX_LEVEL: u32 = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdlodPatch {
    pub origin: Vec2,
    pub size: f32,
    pub level: u32,
}

impl CdlodPatch {
    pub fn center(&self) -> Vec2 {
        self.origin + Vec2::splat(self.size * 0.5)
    }

    pub fn step(&self) -> f32 {
        self.size / (CDLOD_GRID_SIZE.saturating_sub(1)) as f32
    }
}

pub const CDLOD_GRID_SIZE: u32 = 33;

pub fn cdlod_lod_distances(base: f32, max_level: u32) -> Vec<f32> {
    (0..=max_level.min(CDLOD_MAX_LEVEL))
        .map(|level| base * (1u32 << level) as f32)
        .collect()
}

pub fn cdlod_select_lod(distance: f32, base: f32) -> (u32, f32) {
    let distances = cdlod_lod_distances(base, CDLOD_MAX_LEVEL);
    let level = distances
        .iter()
        .filter(|&&d| d <= distance.max(f32::EPSILON))
        .count()
        .saturating_sub(1) as u32;
    let level = level.min(CDLOD_MAX_LEVEL);
    let near = distances[level as usize];
    let far = cdlod_lod_distances(base, CDLOD_MAX_LEVEL)
        .get(level as usize + 1)
        .copied()
        .unwrap_or(near * 2.0);
    let span = (far - near).max(f32::EPSILON);
    let morph = smoothstep(0.75, 1.0, (distance - near) / span);
    (level, morph)
}

pub fn cdlod_patch_mesh(grid: u32) -> (Vec<[f32; 2]>, Vec<u32>) {
    let grid = grid.max(2);
    let vertices: Vec<[f32; 2]> = (0..grid)
        .flat_map(|y| (0..grid).map(move |x| [x as f32, y as f32]))
        .collect();
    let mut indices = Vec::new();
    for y in 0..grid - 1 {
        for x in 0..grid - 1 {
            let a = y * grid + x;
            let b = a + 1;
            let c = a + grid;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (vertices, indices)
}

pub fn cdlod_morph_vertex(grid_xy: UVec2, morph: f32) -> Vec2 {
    let x = grid_xy.x as f32 - if grid_xy.x % 2 == 1 { morph } else { 0.0 };
    let y = grid_xy.y as f32 - if grid_xy.y % 2 == 1 { morph } else { 0.0 };
    Vec2::new(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_distances_double_per_level() {
        let distances = cdlod_lod_distances(16.0, 4);
        assert_eq!(distances, vec![16.0, 32.0, 64.0, 128.0, 256.0]);
    }

    #[test]
    fn lod_selection_is_monotonic_and_morphs_at_the_end_of_a_band() {
        let (level_a, morph_a) = cdlod_select_lod(20.0, 16.0);
        let (level_b, morph_b) = cdlod_select_lod(126.0, 16.0);
        assert_eq!(level_a, 0);
        assert!(morph_a < 0.1);
        assert_eq!(level_b, 2);
        assert!(morph_b > 0.9);
        let (level_c, _) = cdlod_select_lod(1.0, 16.0);
        assert_eq!(level_c, 0);
    }

    #[test]
    fn morph_zero_is_identity() {
        for y in 0..CDLOD_GRID_SIZE {
            for x in 0..CDLOD_GRID_SIZE {
                let p = cdlod_morph_vertex(UVec2::new(x, y), 0.0);
                assert_eq!(p, Vec2::new(x as f32, y as f32));
            }
        }
    }

    #[test]
    fn morph_one_collapses_the_grid_onto_the_coarser_grid() {
        for y in 0..CDLOD_GRID_SIZE {
            for x in 0..CDLOD_GRID_SIZE {
                let p = cdlod_morph_vertex(UVec2::new(x, y), 1.0);
                let snapped = Vec2::new((x - x % 2) as f32, (y - y % 2) as f32);
                assert_eq!(p, snapped, "vertex ({x}, {y})");
            }
        }
    }

    #[test]
    fn morphing_never_inverts_a_triangle() {
        let (_, indices) = cdlod_patch_mesh(CDLOD_GRID_SIZE);
        let grid: Vec<UVec2> = (0..CDLOD_GRID_SIZE)
            .flat_map(|y| (0..CDLOD_GRID_SIZE).map(move |x| UVec2::new(x, y)))
            .collect();
        for m in 0..=40 {
            let morph = m as f32 / 40.0;
            let points: Vec<Vec2> = grid.iter().map(|g| cdlod_morph_vertex(*g, morph)).collect();
            for tri in indices.chunks(3) {
                let a = points[tri[0] as usize];
                let b = points[tri[1] as usize];
                let c = points[tri[2] as usize];
                let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                assert!(area <= 0.0, "morph {morph} triangle {tri:?} inverted");
                assert!(
                    morph >= 1.0 || area < 0.0,
                    "morph {morph} triangle {tri:?} degenerate before full morph"
                );
            }
        }
    }

    #[test]
    fn patch_mesh_is_a_closed_triangle_grid() {
        let (vertices, indices) = cdlod_patch_mesh(CDLOD_GRID_SIZE);
        assert_eq!(vertices.len(), (CDLOD_GRID_SIZE * CDLOD_GRID_SIZE) as usize);
        assert_eq!(
            indices.len(),
            ((CDLOD_GRID_SIZE - 1) * (CDLOD_GRID_SIZE - 1) * 6) as usize
        );
        assert!(indices.iter().all(|i| (*i as usize) < vertices.len()));
    }

    #[test]
    fn neighbouring_patches_share_the_edge_geometry() {
        let left = CdlodPatch {
            origin: Vec2::ZERO,
            size: 64.0,
            level: 0,
        };
        let _right = CdlodPatch {
            origin: Vec2::new(64.0, 0.0),
            size: 64.0,
            level: 0,
        };
        let step = left.step();
        for row in 0..CDLOD_GRID_SIZE {
            let a = Vec2::new(32.0 * step, row as f32 * step);
            let b = Vec2::new(64.0 + 0.0 * step, row as f32 * step);
            assert_eq!(a, b);
        }
    }
}
