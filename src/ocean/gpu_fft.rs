use bevy::prelude::*;

use crate::ocean::fft::quantized_omega;

pub const GRAVITY: f32 = 9.81;
pub const PHILLIPS_GAIN: f32 = 0.008;
pub const PM_PEAK_FACTOR: f32 = 0.74;
pub const PM_SPREAD: f32 = 0.07;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct C {
    pub re: f32,
    pub im: f32,
}

impl C {
    pub fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

pub fn fft1d(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = if inverse {
            std::f32::consts::TAU / len as f32
        } else {
            -std::f32::consts::TAU / len as f32
        };
        let (ws, wc) = angle.sin_cos();
        let step = C { re: wc, im: ws };
        let half = len / 2;
        let mut start = 0;
        while start < n {
            let mut w = C { re: 1.0, im: 0.0 };
            for k in 0..half {
                let a = start + k;
                let b = a + half;
                let t = w.mul(C {
                    re: re[b],
                    im: im[b],
                });
                re[b] = re[a] - t.re;
                im[b] = im[a] - t.im;
                re[a] += t.re;
                im[a] += t.im;
                w = w.mul(step);
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= scale;
        }
        for v in im.iter_mut() {
            *v *= scale;
        }
    }
}

pub fn fft2(re: &mut [f32], im: &mut [f32], n: usize, inverse: bool) {
    for y in 0..n {
        let row_re = &mut re[y * n..(y + 1) * n];
        let row_im = &mut im[y * n..(y + 1) * n];
        fft1d(row_re, row_im, inverse);
    }
    let mut col_re = vec![0.0; n];
    let mut col_im = vec![0.0; n];
    for x in 0..n {
        for y in 0..n {
            col_re[y] = re[y * n + x];
            col_im[y] = im[y * n + x];
        }
        fft1d(&mut col_re, &mut col_im, inverse);
        for y in 0..n {
            re[y * n + x] = col_re[y];
            im[y * n + x] = col_im[y];
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WindSpectrum {
    pub resolution: usize,
    pub tile_size: f32,
    pub wind_speed: f32,
    pub wind_direction: Vec2,
    pub gamma: f32,
    pub loop_period: f32,
}

impl WindSpectrum {
    pub fn wavenumber(&self, index: usize) -> f32 {
        let n = self.resolution as i32;
        let index = index as i32;
        let wrapped = if index > n / 2 { index - n } else { index };
        wrapped as f32 * std::f32::consts::TAU / self.tile_size
    }

    pub fn omega(&self, kx: f32, ky: f32) -> f32 {
        let k = (kx * kx + ky * ky).sqrt();
        quantized_omega(k, self.loop_period)
    }
}

pub fn phillips_jonswap(k_vec: Vec2, wind_speed: f32, wind_dir: Vec2, gamma: f32) -> f32 {
    let k2 = k_vec.length_squared();
    if k2 < 1.0e-12 || wind_speed <= 0.0 {
        return 0.0;
    }
    let k = k2.sqrt();
    let align = k_vec.normalize().dot(wind_dir.normalize());
    if align <= 0.0 {
        return 0.0;
    }
    let length_scale = wind_speed * wind_speed / GRAVITY;
    let phillips =
        PHILLIPS_GAIN * (-(1.0 / (k * length_scale)).powi(2)).exp() / (k2 * k2) * align * align;
    let peak_omega = PM_PEAK_FACTOR * GRAVITY / wind_speed;
    let peak_k = peak_omega * peak_omega / GRAVITY;
    let shift = (k / peak_k).sqrt() - 1.0;
    let enhancement = (-(shift * shift) / (2.0 * PM_SPREAD * PM_SPREAD)).exp();
    let jonswap = gamma.powf(enhancement);
    phillips * jonswap
}

fn hash_unit(mut h: u32) -> f32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h ^= h >> 13;
    (h & 0xFFFF) as f32 / 65536.0
}

fn gaussian_pair(seed: u32) -> (f32, f32) {
    let u1 = hash_unit(seed).max(1.0e-6);
    let u2 = hash_unit(seed ^ 0x9E37_79B9);
    let radius = (-2.0 * u1.ln()).sqrt();
    (
        radius * (std::f32::consts::TAU * u2).cos(),
        radius * (std::f32::consts::TAU * u2).sin(),
    )
}

pub struct SynthesizedField {
    pub height: Vec<f32>,
    pub dx: Vec<f32>,
    pub dy: Vec<f32>,
}

pub fn synthesize(spec: &WindSpectrum, time: f32, seed: u32) -> SynthesizedField {
    let n = spec.resolution;
    let dk = std::f32::consts::TAU / spec.tile_size;
    let scale = (0.125f32).sqrt() * dk * (n as f32) * (n as f32);
    let mut h_re = vec![0.0f32; n * n];
    let mut h_im = vec![0.0f32; n * n];
    for ky in 0..n {
        for kx in 0..n {
            let kx_w = spec.wavenumber(kx);
            let ky_w = spec.wavenumber(ky);
            let mirror_x = (n - kx) % n;
            let mirror_y = (n - ky) % n;
            let before_mirror = kx < mirror_x || (kx == mirror_x && ky <= mirror_y);
            if !before_mirror {
                continue;
            }
            let p = phillips_jonswap(
                vec2(kx_w, ky_w),
                spec.wind_speed,
                spec.wind_direction,
                spec.gamma,
            ) + phillips_jonswap(
                vec2(-kx_w, -ky_w),
                spec.wind_speed,
                spec.wind_direction,
                spec.gamma,
            );
            let cell_key = (ky * n + kx) as u32;
            let (g0, g1) = gaussian_pair(seed.wrapping_mul(2654435761).wrapping_add(cell_key));
            let amp = p.sqrt() * scale;
            let (h0re, h0im) = (g0 * amp, g1 * amp);
            let (g2, g3) = gaussian_pair(seed.wrapping_mul(40503).wrapping_add(cell_key));
            let (h1re, h1im) = (g2 * amp, g3 * amp);
            let omega = spec.omega(kx_w, ky_w);
            let (sn, cs) = (omega * time).sin_cos();
            let a_re = h0re * cs - h0im * sn;
            let a_im = h0re * sn + h0im * cs;
            let b_re = h1re * cs + h1im * sn;
            let b_im = h1im * cs - h1re * sn;
            let cell = ky * n + kx;
            let mcell = mirror_y * n + mirror_x;
            h_re[cell] += a_re + b_re;
            if cell == mcell {
                continue;
            }
            h_im[cell] += a_im + b_im;
            h_re[mcell] += a_re + b_re;
            h_im[mcell] += -a_im - b_im;
        }
    }
    let mut dx_re = h_re.clone();
    let mut dx_im = h_im.clone();
    let mut dy_re = h_re.clone();
    let mut dy_im = h_im.clone();
    for ky in 0..n {
        for kx in 0..n {
            let cell = ky * n + kx;
            let kx_w = spec.wavenumber(kx);
            let ky_w = spec.wavenumber(ky);
            let kill_x = kx == n / 2;
            let kill_y = ky == n / 2;
            dx_re[cell] = if kill_x { 0.0 } else { -h_im[cell] * kx_w };
            dx_im[cell] = if kill_x { 0.0 } else { h_re[cell] * kx_w };
            dy_re[cell] = if kill_y { 0.0 } else { -h_im[cell] * ky_w };
            dy_im[cell] = if kill_y { 0.0 } else { h_re[cell] * ky_w };
        }
    }
    fft2(&mut h_re, &mut h_im, n, true);
    fft2(&mut dx_re, &mut dx_im, n, true);
    fft2(&mut dy_re, &mut dy_im, n, true);
    SynthesizedField {
        height: h_re,
        dx: dx_re,
        dy: dy_re,
    }
}

pub fn spectrum_variance(spec: &WindSpectrum) -> f32 {
    let n = spec.resolution;
    let dk = std::f32::consts::TAU / spec.tile_size;
    let mut sum = 0.0;
    for ky in 0..n {
        for kx in 0..n {
            sum += phillips_jonswap(
                vec2(spec.wavenumber(kx), spec.wavenumber(ky)),
                spec.wind_speed,
                spec.wind_direction,
                spec.gamma,
            ) * dk
                * dk;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft2(
        input_re: &[f32],
        input_im: &[f32],
        n: usize,
        inverse: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out_re = vec![0.0; n * n];
        let mut out_im = vec![0.0; n * n];
        let sign = if inverse { 1.0 } else { -1.0 };
        for oy in 0..n {
            for ox in 0..n {
                let mut re = 0.0;
                let mut im = 0.0;
                for iy in 0..n {
                    for ix in 0..n {
                        let angle = sign * std::f32::consts::TAU * ((ox * ix + oy * iy) as f32)
                            / (n as f32);
                        let (s, c) = angle.sin_cos();
                        let wr = c;
                        let wi = s;
                        let xr = input_re[iy * n + ix];
                        let xi = input_im[iy * n + ix];
                        re += xr * wr - xi * wi;
                        im += xr * wi + xi * wr;
                    }
                }
                if inverse {
                    let scale = 1.0 / (n * n) as f32;
                    re *= scale;
                    im *= scale;
                }
                out_re[oy * n + ox] = re;
                out_im[oy * n + ox] = im;
            }
        }
        (out_re, out_im)
    }

    #[test]
    fn the_fft_matches_the_naive_dft() {
        let n = 16;
        let mut re = vec![0.0f32; n * n];
        let mut im = vec![0.0f32; n * n];
        let mut state = 99u32;
        for i in 0..n * n {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            re[i] = state as f32 / u32::MAX as f32 - 0.5;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            im[i] = state as f32 / u32::MAX as f32 - 0.5;
        }
        let (want_re, want_im) = naive_dft2(&re, &im, n, true);
        fft2(&mut re, &mut im, n, true);
        let mut worst = 0.0f32;
        for i in 0..n * n {
            worst = worst.max((re[i] - want_re[i]).abs() + (im[i] - want_im[i]).abs());
        }
        assert!(worst < 1.0e-3, "inverse transform drift: {worst}");
    }

    fn spectrum(speed: f32) -> WindSpectrum {
        WindSpectrum {
            resolution: 64,
            tile_size: 64.0,
            wind_speed: speed,
            wind_direction: Vec2::X,
            gamma: 3.3,
            loop_period: 240.0,
        }
    }

    #[test]
    fn the_synthesized_energy_tracks_the_spectrum() {
        let spec = spectrum(12.0);
        let expected = spectrum_variance(&spec);
        let mut total = 0.0;
        for seed in 0..12u32 {
            let field = synthesize(&spec, 3.0, seed * 7919 + 7);
            assert!(field.height.iter().all(|h| h.is_finite()));
            let mean = field.height.iter().sum::<f32>() / field.height.len() as f32;
            total += field
                .height
                .iter()
                .map(|h| (h - mean) * (h - mean))
                .sum::<f32>()
                / field.height.len() as f32;
        }
        let variance = total / 12.0;
        assert!(
            (variance - expected).abs() / expected < 0.35,
            "Parseval check: field {variance} vs spectrum {expected}"
        );
    }

    #[test]
    fn stronger_wind_carries_more_energy() {
        let calm = synthesize(&spectrum(5.0), 1.0, 3);
        let storm = synthesize(&spectrum(15.0), 1.0, 3);
        let calm_energy: f32 = calm.height.iter().map(|h| h * h).sum();
        let storm_energy: f32 = storm.height.iter().map(|h| h * h).sum();
        assert!(
            storm_energy > calm_energy,
            "{storm_energy} vs {calm_energy}"
        );
    }

    #[test]
    fn waves_align_with_the_wind() {
        let spec = spectrum(12.0);
        let field = synthesize(&spec, 2.0, 11);
        let var = |values: &[f32]| {
            let mean = values.iter().sum::<f32>() / values.len() as f32;
            values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32
        };
        assert!(
            var(&field.dx) > var(&field.dy),
            "downwind slopes must dominate: dx {} vs dy {}",
            var(&field.dx),
            var(&field.dy)
        );
    }

    #[test]
    fn the_shader_mirrors_the_fft_synth_math() {
        let source = include_str!("../shaders/water/fft_synth.wesl");
        for needle in [
            "0.008",
            "0.74",
            "0.07",
            "9.81",
            "round(omega / delta)",
            "peak_k",
            "h0re * cs - h0im * sn",
            "sqrt(0.125) * dk",
            "dx_re",
            "dy_re",
        ] {
            assert!(
                source.contains(needle),
                "fft_synth.wesl is missing the `{needle}` mirror"
            );
        }
        assert_eq!(PHILLIPS_GAIN, 0.008);
        assert_eq!(PM_PEAK_FACTOR, 0.74);
        assert_eq!(PM_SPREAD, 0.07);
        assert_eq!(GRAVITY, 9.81);
    }

    #[test]
    fn the_field_repeats_after_the_loop_period() {
        let spec = spectrum(12.0);
        let start = synthesize(&spec, 0.0, 5);
        let looped = synthesize(&spec, spec.loop_period, 5);
        let worst = start
            .height
            .iter()
            .zip(looped.height.iter())
            .fold(0.0f32, |acc, (a, b)| acc.max((a - b).abs()));
        assert!(worst < 1.0e-3, "loop wrap drift: {worst}");
    }
}
