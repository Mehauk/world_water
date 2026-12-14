use bevy::prelude::*;

pub const MIN_ROUGHNESS: f32 = 0.005;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeanMoments {
    pub bx: f32,
    pub by: f32,
    pub mxx: f32,
    pub myy: f32,
    pub mxy: f32,
}

impl LeanMoments {
    pub fn from_slopes(slopes: &[Vec2]) -> Self {
        let n = slopes.len().max(1) as f32;
        let mut sum = Vec2::ZERO;
        let mut mxx = 0.0;
        let mut myy = 0.0;
        let mut mxy = 0.0;
        for s in slopes {
            sum += *s;
            mxx += s.x * s.x;
            myy += s.y * s.y;
            mxy += s.x * s.y;
        }
        Self {
            bx: sum.x / n,
            by: sum.y / n,
            mxx: mxx / n,
            myy: myy / n,
            mxy: mxy / n,
        }
    }

    pub fn covariance(&self) -> [[f32; 2]; 2] {
        [
            [self.mxx - self.bx * self.bx, self.mxy - self.bx * self.by],
            [self.mxy - self.bx * self.by, self.myy - self.by * self.by],
        ]
    }

    pub fn rotate(&self, cos: f32, sin: f32) -> Self {
        let bx = cos * self.bx - sin * self.by;
        let by = sin * self.bx + cos * self.by;
        let c = self.covariance();
        let sxx = cos * cos * c[0][0] - 2.0 * sin * cos * c[0][1] + sin * sin * c[1][1];
        let syy = sin * sin * c[0][0] + 2.0 * sin * cos * c[0][1] + cos * cos * c[1][1];
        let sxy = sin * cos * (c[0][0] - c[1][1]) + (cos * cos - sin * sin) * c[0][1];
        Self {
            bx,
            by,
            mxx: sxx + bx * bx,
            myy: syy + by * by,
            mxy: sxy + bx * by,
        }
    }

    pub fn eigenvalues(&self) -> (f32, f32) {
        let c = self.covariance();
        let trace = c[0][0] + c[1][1];
        let det = c[0][0] * c[1][1] - c[0][1] * c[0][1];
        let disc = (trace * trace * 0.25 - det).max(0.0).sqrt();
        (trace * 0.5 + disc, trace * 0.5 - disc)
    }

    pub fn alphas(&self) -> (f32, f32) {
        let (hi, lo) = self.eigenvalues();
        (
            lo.max(0.0).sqrt().max(MIN_ROUGHNESS),
            hi.max(0.0).sqrt().max(MIN_ROUGHNESS),
        )
    }

    pub fn blend(tiles: &[(Self, f32)]) -> Self {
        let total: f32 = tiles.iter().map(|(_, w)| w).sum();
        let squares: f32 = tiles.iter().map(|(_, w)| w * w).sum();
        let mean_norm = total.max(1.0e-6);
        let cov_norm = squares.max(1.0e-6);
        let mut out = Self {
            bx: 0.0,
            by: 0.0,
            mxx: 0.0,
            myy: 0.0,
            mxy: 0.0,
        };
        for (tile, w) in tiles {
            let m = w / mean_norm;
            let n2 = (w * w) / cov_norm;
            out.bx += m * tile.bx;
            out.by += m * tile.by;
            out.mxx += n2 * (tile.mxx - tile.bx * tile.bx);
            out.myy += n2 * (tile.myy - tile.by * tile.by);
            out.mxy += n2 * (tile.mxy - tile.bx * tile.by);
        }
        out.mxx += out.bx * out.bx;
        out.myy += out.by * out.by;
        out.mxy += out.bx * out.by;
        out
    }
}

pub fn moments_from_heights(heights: &[f32], size: usize, scale: f32) -> LeanMoments {
    let mut slopes = Vec::with_capacity((size - 2) * (size - 2));
    for y in 1..size - 1 {
        for x in 1..size - 1 {
            let dx = (heights[y * size + x + 1] - heights[y * size + x - 1]) * scale;
            let dy = (heights[(y + 1) * size + x] - heights[(y - 1) * size + x]) * scale;
            slopes.push(vec2(dx, dy));
        }
    }
    LeanMoments::from_slopes(&slopes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state as f32 / u32::MAX as f32
    }

    fn gaussian(state: &mut u32) -> f32 {
        (lcg(state) + lcg(state) + lcg(state) + lcg(state) + lcg(state) + lcg(state) - 3.0)
            / std::f32::consts::FRAC_1_SQRT_2
    }

    #[test]
    fn the_moments_recover_the_ground_truth_statistics() {
        let mut state = 42u32;
        let slopes: Vec<Vec2> = (0..60_000)
            .map(|_| vec2(gaussian(&mut state) * 0.1, gaussian(&mut state) * 0.05))
            .collect();
        let moments = LeanMoments::from_slopes(&slopes);
        let c = moments.covariance();
        assert!((c[0][0] - 0.01).abs() < 0.001, "xx variance: {}", c[0][0]);
        assert!(
            (c[1][1] - 0.0025).abs() < 0.0005,
            "yy variance: {}",
            c[1][1]
        );
        assert!(c[0][1].abs() < 0.0005, "uncorrelated axes: {}", c[0][1]);
        let (ax, ay) = moments.alphas();
        assert!((ay - 0.1).abs() < 0.005, "major alpha tracks sigma: {ay}");
        assert!((ax - 0.05).abs() < 0.005, "minor alpha tracks sigma: {ax}");
    }

    #[test]
    fn the_flow_rotation_preserves_the_lobe_shape() {
        let moments = LeanMoments {
            bx: 0.02,
            by: -0.01,
            mxx: 0.02,
            myy: 0.008,
            mxy: 0.004,
        };
        let (before_hi, before_lo) = moments.eigenvalues();
        for k in 0..12 {
            let theta = k as f32 * std::f32::consts::FRAC_PI_6;
            let rotated = moments.rotate(theta.cos(), theta.sin());
            let (hi, lo) = rotated.eigenvalues();
            assert!(
                (hi - before_hi).abs() < 1.0e-4,
                "major eigenvalue drifts: {hi}"
            );
            assert!(
                (lo - before_lo).abs() < 1.0e-4,
                "minor eigenvalue drifts: {lo}"
            );
            let c = rotated.covariance();
            let trace = c[0][0] + c[1][1];
            let original = moments.covariance();
            assert!(
                (trace - (original[0][0] + original[1][1])).abs() < 1.0e-4,
                "trace drifts: {trace}"
            );
        }
    }

    #[test]
    fn the_shader_mirrors_the_lean_math() {
        let shader = include_str!("../shaders/water/lean.wesl");
        assert!(shader.contains("n * n * (moments.x - mean.x * mean.x)"));
        assert!(shader.contains("cs * cs * c00 - 2.0 * sn * cs * c01 + sn * sn * c11"));
        assert!(shader.contains("sxx + rbx * rbx"));
        assert!(shader.contains("rot * (world - lean_center(corner)) + off"));
        assert!(shader.contains("atan2(flow.y, flow.x) * ls.flow_gain"));
        assert!(shader.contains("lean_flow_texel(centre)"));
        assert!(shader.contains("lean_mean_bilinear(texels)"));
        assert!(shader.contains("lean_moments_bilinear(texels)"));
        assert!(shader.contains("wrapped * (dims / ls.atlas_size)"));
    }

    #[test]
    fn the_blend_reproduces_an_identical_tile_with_mean_slopes() {
        let tile = LeanMoments {
            bx: 0.05,
            by: -0.02,
            mxx: 0.03,
            myy: 0.012,
            mxy: 0.004,
        };
        let blended = LeanMoments::blend(&[(tile, 1.0), (tile, 0.5), (tile, 0.5)]);
        assert!(
            (blended.bx - tile.bx).abs() < 1.0e-5,
            "mean must not be inflated: {}",
            blended.bx
        );
        assert!((blended.by - tile.by).abs() < 1.0e-5);
        assert!((blended.mxx - tile.mxx).abs() < 1.0e-5);
        assert!((blended.myy - tile.myy).abs() < 1.0e-5);
        assert!((blended.mxy - tile.mxy).abs() < 1.0e-5);
        let c = blended.covariance();
        assert!(c[0][0] >= 0.0, "xx variance negative: {}", c[0][0]);
        assert!(c[1][1] >= 0.0, "yy variance negative: {}", c[1][1]);
    }

    #[test]
    fn the_blend_matches_the_zero_mean_reference_for_mean_slopes() {
        let a = LeanMoments {
            bx: 0.05,
            by: -0.02,
            mxx: 0.03,
            myy: 0.012,
            mxy: 0.004,
        };
        let b = LeanMoments {
            bx: -0.03,
            by: 0.04,
            mxx: 0.02,
            myy: 0.02,
            mxy: -0.002,
        };
        let tiles = [(a, 1.0), (b, 0.5), (a, 0.25)];
        let blended = LeanMoments::blend(&tiles);
        let c = blended.covariance();
        assert!(c[0][0] >= 0.0, "xx variance negative: {}", c[0][0]);
        assert!(c[1][1] >= 0.0, "yy variance negative: {}", c[1][1]);
        let det = c[0][0] * c[1][1] - c[0][1] * c[0][1];
        assert!(
            det >= -1.0e-6,
            "covariance not positive semidefinite: {det}"
        );
        let total: f32 = tiles.iter().map(|(_, w)| w).sum();
        let squares: f32 = tiles.iter().map(|(_, w)| w * w).sum();
        let mut bx = 0.0;
        let mut by = 0.0;
        let mut c00 = 0.0;
        let mut c11 = 0.0;
        let mut c01 = 0.0;
        for (t, w) in tiles {
            bx += w / total * t.bx;
            by += w / total * t.by;
            c00 += w * w / squares * (t.mxx - t.bx * t.bx);
            c11 += w * w / squares * (t.myy - t.by * t.by);
            c01 += w * w / squares * (t.mxy - t.bx * t.by);
        }
        assert!((blended.bx - bx).abs() < 1.0e-6, "mean x: {}", blended.bx);
        assert!((blended.by - by).abs() < 1.0e-6, "mean y: {}", blended.by);
        assert!(
            (blended.mxx - (c00 + bx * bx)).abs() < 1.0e-6,
            "second moment xx: {}",
            blended.mxx
        );
        assert!(
            (blended.myy - (c11 + by * by)).abs() < 1.0e-6,
            "second moment yy: {}",
            blended.myy
        );
        assert!(
            (blended.mxy - (c01 + bx * by)).abs() < 1.0e-6,
            "second moment xy: {}",
            blended.mxy
        );
    }

    #[test]
    fn the_covariance_preserving_blend_keeps_variance() {
        let tile = LeanMoments {
            bx: 0.0,
            by: 0.0,
            mxx: 0.01,
            myy: 0.004,
            mxy: 0.0,
        };
        let blended = LeanMoments::blend(&[(tile, 1.0), (tile, 0.5), (tile, 0.5)]);
        assert!(
            (blended.mxx - tile.mxx).abs() < 1.0e-6,
            "blending identical tiles must not shrink variance: {}",
            blended.mxx
        );
        assert!(
            (blended.myy - tile.myy).abs() < 1.0e-6,
            "blending identical tiles must not shrink variance: {}",
            blended.myy
        );
        let linear: f32 = tile.mxx * (1.0f32 + 0.25 + 0.25) / 4.0;
        assert!(
            linear < tile.mxx,
            "naive mean-blending would shrink: {linear}"
        );
    }

    #[test]
    fn the_mip_moments_match_the_fine_slope_block_statistics() {
        let size = 64;
        let mut state = 7u32;
        let heights: Vec<f32> = (0..size * size).map(|_| gaussian(&mut state)).collect();
        let fine = moments_from_heights(&heights, size, 1.0);
        let mut block_means = Vec::new();
        let mut block_squares = Vec::new();
        for by in 0..size / 4 {
            for bx in 0..size / 4 {
                let mut slopes = Vec::new();
                for y in by * 4 + 1..by * 4 + 3 {
                    for x in bx * 4 + 1..bx * 4 + 3 {
                        let dx = heights[y * size + x + 1] - heights[y * size + x - 1];
                        let dy = heights[(y + 1) * size + x] - heights[(y - 1) * size + x];
                        slopes.push(vec2(dx, dy));
                    }
                }
                let block = LeanMoments::from_slopes(&slopes);
                block_means.push(vec2(block.bx, block.by));
                block_squares.push(block);
            }
        }
        let means = LeanMoments::from_slopes(&block_means);
        assert!(
            (means.bx - fine.bx).abs() < 0.1,
            "block means track the fine mean: {} vs {}",
            means.bx,
            fine.bx
        );
        let avg_mxx: f32 =
            block_squares.iter().map(|b| b.mxx).sum::<f32>() / block_squares.len() as f32;
        assert!(
            (avg_mxx - fine.mxx).abs() < 0.1,
            "block second moments track the fine moments: {avg_mxx} vs {}",
            fine.mxx
        );
    }
}
