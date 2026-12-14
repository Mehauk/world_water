use bevy::prelude::*;

const SQRT3: f32 = 1.732_0508;

#[derive(Clone, Copy, Debug)]
pub struct HexTilingParams {
    pub radius: f32,
    pub exemplar_tiles: u32,
    pub exemplar_size: f32,
}

impl Default for HexTilingParams {
    fn default() -> Self {
        Self {
            radius: 256.0,
            exemplar_tiles: 16,
            exemplar_size: 64.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HexCell {
    pub corners: [IVec2; 3],
    pub weights: [f32; 3],
}

pub fn hex_lattice(p: Vec2, radius: f32) -> HexCell {
    let a = SQRT3 * radius;
    let u = (p.x - p.y / SQRT3) / a;
    let v = (2.0 * p.y) / (SQRT3 * a);
    let i = u.floor();
    let j = v.floor();
    let fx = u - i;
    let fy = v - j;
    let (corners, bary) = if fx + fy <= 1.0 {
        (
            [
                IVec2::new(i as i32, j as i32),
                IVec2::new(i as i32 + 1, j as i32),
                IVec2::new(i as i32, j as i32 + 1),
            ],
            [1.0 - fx - fy, fx, fy],
        )
    } else {
        (
            [
                IVec2::new(i as i32 + 1, j as i32),
                IVec2::new(i as i32, j as i32 + 1),
                IVec2::new(i as i32 + 1, j as i32 + 1),
            ],
            [fx + fy - 1.0, 1.0 - fx, 1.0 - fy],
        )
    };
    let smooth: Vec3 = vec3(
        bary[0] * bary[0] * (3.0 - 2.0 * bary[0]),
        bary[1] * bary[1] * (3.0 - 2.0 * bary[1]),
        bary[2] * bary[2] * (3.0 - 2.0 * bary[2]),
    );
    let norm = (smooth.x * smooth.x + smooth.y * smooth.y + smooth.z * smooth.z)
        .sqrt()
        .max(1.0e-6);
    HexCell {
        corners,
        weights: [smooth.x / norm, smooth.y / norm, smooth.z / norm],
    }
}

pub fn hex_center(corner: IVec2, radius: f32) -> Vec2 {
    let a = SQRT3 * radius;
    vec2(
        a * (corner.x as f32 + 0.5 * corner.y as f32),
        corner.y as f32 * 1.5 * radius,
    )
}

pub fn hex_tile_id(corner: IVec2, seed: u32) -> u32 {
    let mut h = (corner.x as u32).wrapping_mul(0x9E37_79B1)
        ^ (corner.y as u32).wrapping_mul(0x85EB_CA77)
        ^ seed.wrapping_mul(0x2722_0A95);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h ^= h >> 13;
    h
}

#[derive(Clone, Copy, Debug)]
pub struct HexTiler {
    pub params: HexTilingParams,
    pub seed: u32,
}

impl HexTiler {
    pub fn sample(&self, p: Vec2, exemplar: &dyn Fn(u32, Vec2) -> f32) -> f32 {
        let cell = hex_lattice(p, self.params.radius);
        let mut sum = 0.0;
        for k in 0..3 {
            let hash = hex_tile_id(cell.corners[k], self.seed);
            let tile = hash % self.params.exemplar_tiles;
            let offset = vec2(
                ((hash >> 4) % 1024) as f32 / 1024.0,
                ((hash >> 14) % 1024) as f32 / 1024.0,
            ) * self.params.exemplar_size;
            let local = p - hex_center(cell.corners[k], self.params.radius) + offset;
            let wrapped = vec2(
                local.x.rem_euclid(self.params.exemplar_size),
                local.y.rem_euclid(self.params.exemplar_size),
            );
            sum += cell.weights[k] * exemplar(tile, wrapped);
        }
        sum
    }
}

pub fn hex_exemplar_bilinear(texels: Vec2, dims: IVec2, fetch: &dyn Fn(IVec2) -> f32) -> f32 {
    let pos = texels - Vec2::splat(0.5);
    let lo = pos.floor();
    let f = pos - lo;
    let wrap = |p: IVec2| IVec2::new(p.x.rem_euclid(dims.x), p.y.rem_euclid(dims.y));
    let lx = lo.x as i32;
    let ly = lo.y as i32;
    let a = fetch(wrap(IVec2::new(lx, ly)));
    let b = fetch(wrap(IVec2::new(lx + 1, ly)));
    let c = fetch(wrap(IVec2::new(lx, ly + 1)));
    let d = fetch(wrap(IVec2::new(lx + 1, ly + 1)));
    let bottom = a + (b - a) * f.x;
    let top = c + (d - c) * f.x;
    bottom + (top - bottom) * f.y
}

pub fn autocorrelation(field: &[f32], size: usize, lag: usize) -> f32 {
    let mut num = 0.0;
    let mut den = 0.0;
    let mean = field.iter().sum::<f32>() / field.len() as f32;
    for y in 0..size {
        for x in 0..size {
            let here = field[y * size + x] - mean;
            let shifted = field[y * size + (x + lag) % size] - mean;
            num += here * shifted;
            den += here * here;
        }
    }
    num / den.max(1.0e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lattice_finds_the_three_nearest_centers() {
        let cell = hex_lattice(vec2(0.0, 0.0), 100.0);
        assert_eq!(cell.corners[0], IVec2::new(0, 0));
        assert!((cell.weights[0] - 1.0).abs() < 1.0e-5);
        assert!(cell.weights[1].abs() < 1.0e-5 && cell.weights[2].abs() < 1.0e-5);
        let center = hex_center(IVec2::new(3, -2), 100.0);
        let at = hex_lattice(center, 100.0);
        assert!(at.corners.contains(&IVec2::new(3, -2)));
        let on_corner = at.weights[at
            .corners
            .iter()
            .position(|c| *c == IVec2::new(3, -2))
            .unwrap()];
        assert!((on_corner - 1.0).abs() < 1.0e-4);
    }

    #[test]
    fn the_weights_are_covariance_preserving() {
        for k in 0..64 {
            let p = vec2(k as f32 * 13.7, k as f32 * 7.3);
            let cell = hex_lattice(p, 100.0);
            let squares: f32 = cell.weights.iter().map(|w| w * w).sum();
            assert!(
                (squares - 1.0).abs() < 1.0e-4,
                "sum of squared weights is one at every texel: {squares}"
            );
        }
    }

    fn pattern(seed: u32, x: i32, y: i32) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
            ^ (y as u32).wrapping_mul(0x85EB_CA77)
            ^ seed.wrapping_mul(0x2722_0A95);
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        (h & 0xFFFF) as f32 / 65535.0 * 2.0 - 1.0
    }

    #[test]
    fn hex_tiling_suppresses_the_exemplar_periodicity() {
        let size = 128;
        let period = 16;
        let naive = |p: Vec2| pattern(0, p.x.floor() as i32 % period, p.y.floor() as i32 % period);
        let exemplar =
            |tile: u32, local: Vec2| pattern(tile, local.x.floor() as i32, local.y.floor() as i32);
        let tiler = HexTiler {
            params: HexTilingParams {
                radius: 6.0,
                exemplar_tiles: 8,
                exemplar_size: 16.0,
            },
            seed: 7,
        };
        let mut naive_field = Vec::with_capacity(size * size);
        let mut hex_field = Vec::with_capacity(size * size);
        for y in 0..size {
            for x in 0..size {
                let p = vec2(x as f32, y as f32);
                naive_field.push(naive(p));
                hex_field.push(tiler.sample(p, &exemplar));
            }
        }
        let naive_peak = autocorrelation(&naive_field, size, period as usize);
        let hex_peak = autocorrelation(&hex_field, size, period as usize);
        assert!(
            naive_peak > 0.9,
            "naive tiling repeats the exemplar: {naive_peak}"
        );
        assert!(
            hex_peak < naive_peak * 0.5,
            "hex tiling must suppress the periodic peak: naive {naive_peak} hex {hex_peak}"
        );
    }

    #[test]
    fn the_shader_mirrors_the_hex_algebra() {
        let shader = include_str!("../shaders/water/hex_tiling.wesl");
        assert!(shader.contains("b * b * (3.0 - 2.0 * b)"));
        assert!(shader.contains("if (fx + fy <= 1.0)"));
        assert!(shader.contains("max(sqrt(s0 * s0 + s1 * s1 + s2 * s2), 1.0e-6)"));
        assert!(shader.contains("rot * (world - centre) + off"));
        assert!(shader.contains("local - floor(local / ht.exemplar_size) * ht.exemplar_size"));
        assert!(shader.contains("hash % ht.exemplar_tiles"));
        assert!(shader.contains("textureLoad(ht_flow, ht_flow_texel(centre), 0)"));
        assert!(shader.contains("transpose(rot) * atlas_slope"));
        assert!(shader.contains("dims / ht.exemplar_size"));
    }

    #[test]
    fn bilinear_reproduces_a_linear_ramp_exactly() {
        let dims = IVec2::new(16, 16);
        let ramp = |p: IVec2| 0.5 * p.x as f32 + 0.25 * p.y as f32;
        for t in [
            Vec2::new(3.0, 4.0),
            Vec2::new(3.5, 4.5),
            Vec2::new(2.25, 9.75),
        ] {
            let got = hex_exemplar_bilinear(t, dims, &ramp);
            let want = 0.5 * (t.x - 0.5) + 0.25 * (t.y - 0.5);
            assert!((got - want).abs() < 1.0e-5, "at {t}: {got} vs {want}");
        }
    }

    #[test]
    fn bilinear_wraps_across_the_exemplar_seam() {
        let dims = IVec2::new(16, 16);
        let edge = |p: IVec2| if p.x == 0 { 1.0 } else { 0.0 };
        let at_seam = hex_exemplar_bilinear(Vec2::new(16.0, 0.5), dims, &edge);
        assert!(
            (at_seam - 0.5).abs() < 1.0e-5,
            "seam blends texel 15 with texel 0"
        );
    }

    #[test]
    fn the_tile_hash_is_stable_and_scattered() {
        assert_eq!(
            hex_tile_id(IVec2::new(4, 9), 1),
            hex_tile_id(IVec2::new(4, 9), 1)
        );
        assert_ne!(
            hex_tile_id(IVec2::new(4, 9), 1),
            hex_tile_id(IVec2::new(5, 9), 1)
        );
        let mut buckets = [0u32; 4];
        for i in 0..256 {
            buckets[(hex_tile_id(IVec2::new(i, 0), 3) % 4) as usize] += 1;
        }
        assert!(buckets.iter().all(|b| *b > 32), "hash spreads: {buckets:?}");
    }
}
