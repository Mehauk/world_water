use std::f32::consts::TAU;

use bevy::{
    asset::RenderAssetUsages,
    image::ImageSampler,
    prelude::*,
    render::{
        Extract, ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
        render_asset::RenderAssets,
        render_resource::{
            BindGroup, BindGroupEntry, BindGroupLayoutDescriptor, BindingResource,
            CachedComputePipelineId, Extent3d, PipelineCache, ShaderType, Texture, TextureDimension,
            TextureFormat, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
    },
    shader::Shader,
};
use bevy_shader_kit::compute::{
    begin_encoder, begin_pass, bind_group, dispatch_into, groups_for, queue_compute,
    sampled_2d_unfilterable, storage_2d_write, uniform,
};
use bevy_shader_kit::math::smoothstep;

use crate::ocean::fft::{FftWaterTextures, quantized_omega};
use crate::ocean::forcing::SurfaceForcing;
use crate::ocean::quality::WaterQualityConfig;
use crate::render::surface_wave::StagedUniform;

pub const GRAVITY: f32 = 9.81;
pub const PHILLIPS_GAIN: f32 = 0.008;
pub const PM_PEAK_FACTOR: f32 = 0.74;
pub const PM_SPREAD: f32 = 0.07;
pub const NO_BAND: (f32, f32) = (0.0, 1.0e9);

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
    pub choppiness: f32,
    pub min_wavelength: f32,
    pub max_wavelength: f32,
}

impl WindSpectrum {
    pub fn wavenumber(&self, index: usize) -> f32 {
        let n = self.resolution as i32;
        let index = index as i32;
        let wrapped = if index > n / 2 { index - n } else { index };
        wrapped as f32 * TAU / self.tile_size
    }

    pub fn omega(&self, kx: f32, ky: f32) -> f32 {
        let k = (kx * kx + ky * ky).sqrt();
        if self.loop_period <= 0.0 {
            return (GRAVITY * k).sqrt();
        }
        quantized_omega(k, self.loop_period)
    }
}

pub fn phillips_jonswap(k_vec: Vec2, wind_speed: f32, wind_dir: Vec2, gamma: f32) -> f32 {
    phillips_banded(k_vec, wind_speed, wind_dir, gamma, NO_BAND)
}

pub fn phillips_banded(
    k_vec: Vec2,
    wind_speed: f32,
    wind_dir: Vec2,
    gamma: f32,
    band: (f32, f32),
) -> f32 {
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
    let wavelength = TAU / k;
    let floor = band.0.max(1.0e-3);
    let gate = smoothstep(floor * 0.6, floor * 1.4, wavelength)
        * (1.0 - smoothstep(band.1 * 0.6, band.1 * 1.4, wavelength));
    phillips * jonswap * gate
}

#[derive(Clone, Copy, Debug)]
pub struct FftCascade {
    pub tile_size: f32,
    pub loop_period: f32,
    pub choppiness: f32,
    pub min_wavelength: f32,
    pub max_wavelength: f32,
    pub seed: u32,
    pub wind_gain: f32,
    pub direction_offset: f32,
    pub strength: f32,
    pub fade_start: f32,
    pub fade_end: f32,
}

impl FftCascade {
    pub const SWELL: Self = Self {
        tile_size: 240.0,
        loop_period: 0.0,
        choppiness: 0.9,
        min_wavelength: 24.0,
        max_wavelength: 120.0,
        seed: 0x5EA0_1234,
        wind_gain: 1.0,
        direction_offset: 0.0,
        strength: 1.0,
        fade_start: 250.0,
        fade_end: 500.0,
    };

    pub const MID: Self = Self {
        tile_size: 45.0,
        loop_period: 0.0,
        choppiness: 1.1,
        min_wavelength: 2.5,
        max_wavelength: 20.0,
        seed: 0x9F3C_7712,
        wind_gain: 0.9,
        direction_offset: 0.4,
        strength: 1.0,
        fade_start: 40.0,
        fade_end: 120.0,
    };

    pub const CAPILLARY: Self = Self {
        tile_size: 7.0,
        loop_period: 0.0,
        choppiness: 1.2,
        min_wavelength: 0.06,
        max_wavelength: 1.6,
        seed: 0x2C7B_5501,
        wind_gain: 0.8,
        direction_offset: -0.7,
        strength: 1.0,
        fade_start: 10.0,
        fade_end: 35.0,
    };

    pub fn wind_angle(&self, forcing: &SurfaceForcing) -> f32 {
        forcing.wind_direction.to_angle() + self.direction_offset
    }

    pub fn spectrum(&self, forcing: &SurfaceForcing, resolution: usize) -> WindSpectrum {
        let angle = self.wind_angle(forcing);
        WindSpectrum {
            resolution,
            tile_size: self.tile_size,
            wind_speed: forcing.wind_speed * self.wind_gain,
            wind_direction: Vec2::new(angle.cos(), angle.sin()),
            gamma: 3.3,
            loop_period: self.loop_period,
            choppiness: self.choppiness,
            min_wavelength: self.min_wavelength,
            max_wavelength: self.max_wavelength,
        }
    }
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
            sum += phillips_banded(
                vec2(spec.wavenumber(kx), spec.wavenumber(ky)),
                spec.wind_speed,
                spec.wind_direction,
                spec.gamma,
                (spec.min_wavelength, spec.max_wavelength),
            ) * dk
                * dk;
        }
    }
    sum
}

pub fn dif_line(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut len = n;
    while len >= 2 {
        let half = len / 2;
        for i in 0..n / 2 {
            let k = i % half;
            let j = (i / half) * len + k;
            let angle = TAU * k as f32 / len as f32;
            let (tw_sin, tw_cos) = angle.sin_cos();
            let ur = re[j];
            let ui = im[j];
            let vr = re[j + half];
            let vi = im[j + half];
            re[j] = ur + vr;
            im[j] = ui + vi;
            let dr = ur - vr;
            let di = ui - vi;
            re[j + half] = dr * tw_cos - di * tw_sin;
            im[j + half] = dr * tw_sin + di * tw_cos;
        }
        len = half;
    }
}

pub fn dif_fft2(re: &mut [f32], im: &mut [f32], n: usize) {
    let mut out_re = vec![0.0f32; n * n];
    let mut out_im = vec![0.0f32; n * n];
    let mut line_re = vec![0.0f32; n];
    let mut line_im = vec![0.0f32; n];
    for line in 0..n {
        for i in 0..n {
            line_re[i] = re[i * n + line];
            line_im[i] = im[i * n + line];
        }
        dif_line(&mut line_re, &mut line_im);
        for i in 0..n {
            out_re[i * n + line] = line_re[i];
            out_im[i * n + line] = line_im[i];
        }
    }
    for line in 0..n {
        for i in 0..n {
            line_re[i] = out_re[line * n + i];
            line_im[i] = out_im[line * n + i];
        }
        dif_line(&mut line_re, &mut line_im);
        for i in 0..n {
            re[line * n + i] = line_re[i];
            im[line * n + i] = line_im[i];
        }
    }
}

pub fn bitrev(value: usize, bits: u32) -> usize {
    if bits == 0 {
        return 0;
    }
    ((value as u32).reverse_bits() >> (32 - bits)) as usize
}

fn pack_c(real: C, imag: C) -> C {
    C {
        re: real.re - imag.im,
        im: real.im + imag.re,
    }
}

#[derive(Clone, Debug)]
pub struct FrameSpectra {
    pub h: Vec<C>,
    pub dx: Vec<C>,
    pub dz: Vec<C>,
    pub sx: Vec<C>,
    pub sz: Vec<C>,
    pub jxx: Vec<C>,
    pub jzz: Vec<C>,
    pub jxz: Vec<C>,
}

pub fn frame_spectra(spec: &WindSpectrum, time: f32, seed: u32) -> FrameSpectra {
    let n = spec.resolution;
    let cells = n * n;
    let dk = TAU / spec.tile_size;
    let band = (spec.min_wavelength, spec.max_wavelength);
    let mut h_re = vec![0.0f32; cells];
    let mut h_im = vec![0.0f32; cells];
    let mut omega = vec![0.0f32; cells];
    for iz in 0..n {
        for ix in 0..n {
            let kx = spec.wavenumber(ix);
            let kz = spec.wavenumber(iz);
            let p = phillips_banded(
                vec2(kx, kz),
                spec.wind_speed,
                spec.wind_direction,
                spec.gamma,
                band,
            );
            let amp = 0.5 * dk * n as f32 * n as f32 * p.sqrt();
            let key = (iz * n + ix) as u32 ^ seed.wrapping_mul(0x9E37_79B1);
            let (g0, g1) = gaussian_pair(key);
            let index = iz * n + ix;
            h_re[index] = g0 * amp;
            h_im[index] = g1 * amp;
            omega[index] = spec.omega(kx, kz);
        }
    }
    let mut h = vec![C { re: 0.0, im: 0.0 }; cells];
    let mut dx = h.clone();
    let mut dz = h.clone();
    let mut sx = h.clone();
    let mut sz = h.clone();
    let mut jxx = h.clone();
    let mut jzz = h.clone();
    let mut jxz = h.clone();
    let half = n / 2;
    let lam = spec.choppiness;
    for iz in 0..n {
        for ix in 0..n {
            let index = iz * n + ix;
            let mir_ix = (n - ix) % n;
            let mir_iz = (n - iz) % n;
            let mirror = mir_iz * n + mir_ix;
            let (sn, cs) = (omega[index] * time).sin_cos();
            let a = C {
                re: h_re[index],
                im: h_im[index],
            };
            let b = C {
                re: h_re[mirror],
                im: h_im[mirror],
            };
            let spin = C { re: cs, im: sn };
            let wave = a.mul(spin);
            let conj = C {
                re: b.re,
                im: -b.im,
            };
            let back = conj.mul(C { re: cs, im: -sn });
            let h_here = C {
                re: wave.re + back.re,
                im: wave.im + back.im,
            };
            let kx = spec.wavenumber(ix);
            let kz = spec.wavenumber(iz);
            let k = (kx * kx + kz * kz).sqrt();
            let inv_k = if k > 1.0e-4 { 1.0 / k } else { 0.0 };
            let ih = C {
                re: -h_here.im,
                im: h_here.re,
            };
            let kill_x = ix == half;
            let kill_z = iz == half;
            h[index] = h_here;
            sx[index] = if kill_x { C { re: 0.0, im: 0.0 } } else { scale(kx, ih) };
            sz[index] = if kill_z { C { re: 0.0, im: 0.0 } } else { scale(kz, ih) };
            dx[index] = if kill_x {
                C { re: 0.0, im: 0.0 }
            } else {
                scale(-lam * kx * inv_k, ih)
            };
            dz[index] = if kill_z {
                C { re: 0.0, im: 0.0 }
            } else {
                scale(-lam * kz * inv_k, ih)
            };
            jxx[index] = scale(lam * kx * kx * inv_k, h_here);
            jzz[index] = scale(lam * kz * kz * inv_k, h_here);
            jxz[index] = if kill_x || kill_z {
                C { re: 0.0, im: 0.0 }
            } else {
                scale(lam * kx * kz * inv_k, h_here)
            };
        }
    }
    FrameSpectra {
        h,
        dx,
        dz,
        sx,
        sz,
        jxx,
        jzz,
        jxz,
    }
}

fn scale(value: f32, c: C) -> C {
    C {
        re: value * c.re,
        im: value * c.im,
    }
}

#[derive(Clone, Debug)]
pub struct LiveFrame {
    pub displacement: Vec<[f32; 4]>,
    pub derivatives: Vec<[f32; 4]>,
}

fn inverse_packed(fields: [Vec<C>; 4], n: usize) -> [Vec<C>; 4] {
    let mut out = [
        vec![C { re: 0.0, im: 0.0 }; n * n],
        vec![C { re: 0.0, im: 0.0 }; n * n],
        vec![C { re: 0.0, im: 0.0 }; n * n],
        vec![C { re: 0.0, im: 0.0 }; n * n],
    ];
    for slot in 0..4 {
        let mut re = vec![0.0f32; n * n];
        let mut im = vec![0.0f32; n * n];
        for i in 0..n * n {
            re[i] = fields[slot][i].re;
            im[i] = fields[slot][i].im;
        }
        dif_fft2(&mut re, &mut im, n);
        out[slot] = (0..n * n)
            .map(|i| C { re: re[i], im: im[i] })
            .collect();
    }
    out
}

pub fn synthesize_live(spec: &WindSpectrum, time: f32, seed: u32) -> LiveFrame {
    let n = spec.resolution;
    let cells = n * n;
    let spectra = frame_spectra(spec, time, seed);
    let mut packed = [
        vec![C { re: 0.0, im: 0.0 }; cells],
        vec![C { re: 0.0, im: 0.0 }; cells],
        vec![C { re: 0.0, im: 0.0 }; cells],
        vec![C { re: 0.0, im: 0.0 }; cells],
    ];
    for i in 0..cells {
        packed[0][i] = pack_c(spectra.h[i], spectra.dx[i]);
        packed[1][i] = pack_c(spectra.dz[i], spectra.sx[i]);
        packed[2][i] = pack_c(spectra.sz[i], spectra.jxx[i]);
        packed[3][i] = pack_c(spectra.jzz[i], spectra.jxz[i]);
    }
    let done = inverse_packed(packed, n);
    let inv_n2 = 1.0 / (n * n) as f32;
    let bits = n.trailing_zeros();
    let mut displacement = vec![[0.0f32; 4]; cells];
    let mut derivatives = vec![[0.0f32; 4]; cells];
    for iz in 0..n {
        for ix in 0..n {
            let src = bitrev(iz, bits) * n + bitrev(ix, bits);
            let dy = done[0][src].re * inv_n2;
            let dx = done[0][src].im * inv_n2;
            let dz = done[1][src].re * inv_n2;
            let sx = done[1][src].im * inv_n2;
            let sz = done[2][src].re * inv_n2;
            let jxx = done[2][src].im * inv_n2;
            let jzz = done[3][src].re * inv_n2;
            let jxz = done[3][src].im * inv_n2;
            let jacobian = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;
            let index = iz * n + ix;
            displacement[index] = [dx, dy, dz, jacobian];
            derivatives[index] = [sx, sz, (1.0 - jacobian).max(0.0), 0.0];
        }
    }
    LiveFrame {
        displacement,
        derivatives,
    }
}

pub fn downsample_box(source: &[[f32; 4]], width: usize, height: usize) -> Vec<[f32; 4]> {
    let w = (width / 2).max(1);
    let h = (height / 2).max(1);
    let last_x = width - 1;
    let last_y = height - 1;
    let mut out = vec![[0.0f32; 4]; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = (x * 2).min(last_x);
            let x1 = (x * 2 + 1).min(last_x);
            let y0 = (y * 2).min(last_y);
            let y1 = (y * 2 + 1).min(last_y);
            let mut sum = [0.0f32; 4];
            for (sx, sy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let texel = source[sy * width + sx];
                for c in 0..4 {
                    sum[c] += texel[c];
                }
            }
            out[y * w + x] = [sum[0] * 0.25, sum[1] * 0.25, sum[2] * 0.25, sum[3] * 0.25];
        }
    }
    out
}

pub const FFT_SYNTH_SHADER_PATH: &str = "embedded://world_water/shaders/water/fft_synth.wesl";

const SYNTH: &str = "fft_synth";
const SYNTH_WORKGROUP: u32 = 8;
const SYNTH_MIN_RESOLUTION: usize = 8;
const SYNTH_MAX_RESOLUTION: usize = 256;
const SYNTH_WARMUP_FRAMES: u32 = 6;
const SPECTRUM_STAGE: usize = 0;
const FRAME_STAGE: usize = 1;
const ROWS_STAGE: usize = 2;
const COLS_STAGE: usize = 3;
const WRITE_STAGE: usize = 4;
const MIP_STAGE: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct FftSynthUniform {
    pub size: u32,
    pub tile_size: f32,
    pub wind_speed: f32,
    pub wind_angle: f32,
    pub gamma: f32,
    pub loop_period: f32,
    pub time: f32,
    pub seed: u32,
    pub axis: u32,
    pub mip: u32,
    pub choppiness: f32,
    pub min_wavelength: f32,
    pub max_wavelength: f32,
    pub pad1: f32,
    pub pad2: f32,
    pub pad3: f32,
}

fn synth_uniform(
    cascade: &FftCascade,
    resolution: usize,
    forcing: &SurfaceForcing,
    time: f32,
) -> FftSynthUniform {
    FftSynthUniform {
        size: resolution as u32,
        tile_size: cascade.tile_size,
        wind_speed: forcing.wind_speed * cascade.wind_gain,
        wind_angle: cascade.wind_angle(forcing),
        gamma: 3.3,
        loop_period: cascade.loop_period,
        time,
        seed: cascade.seed,
        choppiness: cascade.choppiness,
        min_wavelength: cascade.min_wavelength,
        max_wavelength: cascade.max_wavelength,
        ..default()
    }
}

fn plane_handles<const N: usize>() -> [Handle<Image>; N] {
    std::array::from_fn(|_| Handle::default())
}

fn mip_levels(resolution: usize) -> u32 {
    (resolution as f32).log2() as u32 + 1
}

fn mip_stages(resolution: usize) -> usize {
    (mip_levels(resolution) as usize).saturating_sub(1)
}

fn mip_target(source: u32) -> u32 {
    (source.max(1) + 1) / 2
}

fn synth_supported(resolution: usize) -> bool {
    resolution >= SYNTH_MIN_RESOLUTION
        && resolution <= SYNTH_MAX_RESOLUTION
        && resolution.is_power_of_two()
}

fn scratch_image(resolution: usize, layers: u32, format: TextureFormat) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width: resolution as u32,
            height: resolution as u32,
            depth_or_array_layers: layers,
        },
        TextureDimension::D2,
        format,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_descriptor.usage |=
        TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING;
    image
}

const BAND_ARRAY_LAYERS: u32 = 2;

fn banded_image(resolution: usize, levels: u32) -> Image {
    let mut image = scratch_image(resolution, BAND_ARRAY_LAYERS, TextureFormat::Rgba16Float);
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(crate::ocean::fft::fft_sampler_descriptor());
    image
}

fn plane_view(texture: &Texture, mip: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..default()
    })
}

#[derive(Resource)]
pub struct GpuFftField {
    pub enabled: bool,
    pub ready: bool,
    pub dispatched: bool,
    pub resolution: usize,
    pub time: f32,
    pub epoch: u32,
    pub cascades: [FftCascade; 3],
    pub forcing: SurfaceForcing,
    warmup: u32,
    h0: [Handle<Image>; 3],
    omega: [Handle<Image>; 3],
    src: [[Handle<Image>; 4]; 3],
    dst: [[Handle<Image>; 4]; 3],
    displacement: [Handle<Image>; 3],
    derivatives: [Handle<Image>; 3],
}

impl Default for GpuFftField {
    fn default() -> Self {
        Self {
            enabled: false,
            ready: false,
            dispatched: false,
            resolution: 0,
            time: 0.0,
            epoch: 1,
            cascades: [FftCascade::SWELL, FftCascade::MID, FftCascade::CAPILLARY],
            forcing: SurfaceForcing::default(),
            warmup: 0,
            h0: plane_handles(),
            omega: plane_handles(),
            src: [plane_handles(), plane_handles(), plane_handles()],
            dst: [plane_handles(), plane_handles(), plane_handles()],
            displacement: plane_handles(),
            derivatives: plane_handles(),
        }
    }
}

impl GpuFftField {
    fn allocate(&mut self, resolution: usize, images: &mut Assets<Image>) {
        self.resolution = resolution;
        self.ready = false;
        self.dispatched = false;
        self.warmup = 0;
        self.epoch += 1;
        let levels = mip_levels(resolution);
        for cascade in 0..3 {
            self.h0[cascade] = images.add(scratch_image(resolution, 1, TextureFormat::Rg32Float));
            self.omega[cascade] =
                images.add(scratch_image(resolution, 1, TextureFormat::R32Float));
            for slot in 0..4 {
                self.src[cascade][slot] =
                    images.add(scratch_image(resolution, 1, TextureFormat::Rg32Float));
                self.dst[cascade][slot] =
                    images.add(scratch_image(resolution, 1, TextureFormat::Rg32Float));
            }
            self.displacement[cascade] = images.add(banded_image(resolution, levels));
            self.derivatives[cascade] = images.add(banded_image(resolution, levels));
        }
    }
}

fn prepare_gpu_fft(
    quality: Option<Res<WaterQualityConfig>>,
    mut field: ResMut<GpuFftField>,
    mut images: ResMut<Assets<Image>>,
) {
    let Some(quality) = quality else {
        return;
    };
    let usable = synth_supported(quality.fft_resolution);
    field.enabled = quality.fft_live && usable;
    if !field.enabled {
        field.ready = false;
        return;
    }
    if field.resolution != quality.fft_resolution {
        field.allocate(quality.fft_resolution, &mut images);
    }
}

fn sync_gpu_fft_spectrum(forcing: Res<SurfaceForcing>, mut field: ResMut<GpuFftField>) {
    if !field.enabled || field.forcing == *forcing {
        return;
    }
    field.forcing = *forcing;
    field.epoch += 1;
}

fn advance_gpu_fft_time(time: Res<Time>, mut field: ResMut<GpuFftField>) {
    if !field.enabled {
        return;
    }
    field.time = time.elapsed_secs();
    field.warmup += 1;
    if field.warmup >= SYNTH_WARMUP_FRAMES {
        field.ready = true;
    }
}

fn publish_gpu_fft(field: Res<GpuFftField>, mut textures: Option<ResMut<FftWaterTextures>>) {
    let (Some(textures), true) = (textures.as_deref_mut(), field.ready && field.dispatched) else {
        return;
    };
    if textures.live && textures.swell_displacement == field.displacement[0] {
        return;
    }
    textures.ready = true;
    textures.live = true;
    textures.cascades = field.cascades;
    textures.swell_displacement = field.displacement[0].clone();
    textures.swell_derivatives = field.derivatives[0].clone();
    textures.chop_displacement = field.displacement[1].clone();
    textures.chop_derivatives = field.derivatives[1].clone();
    textures.cap_derivatives = field.derivatives[2].clone();
    info!(
        "live FFT: {}x{} x {} cascades",
        field.resolution,
        field.resolution,
        field.cascades.len()
    );
}

#[derive(Clone)]
struct ExtractedCascade {
    spectra: FftSynthUniform,
    frame: FftSynthUniform,
    rows: FftSynthUniform,
    cols: FftSynthUniform,
    write: FftSynthUniform,
    mips: Vec<FftSynthUniform>,
    h0: Handle<Image>,
    omega: Handle<Image>,
    src: [Handle<Image>; 4],
    dst: [Handle<Image>; 4],
    displacement: Handle<Image>,
    derivatives: Handle<Image>,
}

#[derive(Resource, Default, Clone)]
struct ExtractedGpuFft {
    ready: bool,
    epoch: u32,
    shader: Option<Handle<Shader>>,
    cascades: Vec<ExtractedCascade>,
}

fn extract_gpu_fft(
    field: Extract<Res<GpuFftField>>,
    shader: Extract<Res<GpuFftShader>>,
    mut extracted: ResMut<ExtractedGpuFft>,
) {
    extracted.ready = field.enabled && field.ready;
    extracted.epoch = field.epoch;
    extracted.shader = Some(shader.0.clone());
    if !extracted.ready {
        extracted.cascades.clear();
        return;
    }
    extracted.cascades = (0..3)
        .map(|index| {
            let cascade = &field.cascades[index];
            let base = synth_uniform(cascade, field.resolution, &field.forcing, field.time);
            let mips = (0..mip_stages(field.resolution))
                .map(|level| FftSynthUniform {
                    mip: level as u32,
                    ..base
                })
                .collect();
            ExtractedCascade {
                spectra: base,
                frame: base,
                rows: FftSynthUniform { axis: 0, ..base },
                cols: FftSynthUniform { axis: 1, ..base },
                write: base,
                mips,
                h0: field.h0[index].clone(),
                omega: field.omega[index].clone(),
                src: field.src[index].clone(),
                dst: field.dst[index].clone(),
                displacement: field.displacement[index].clone(),
                derivatives: field.derivatives[index].clone(),
            }
        })
        .collect();
}

fn sync_gpu_fft_dispatched(mut main_world: ResMut<MainWorld>, state: Res<GpuFftState>) {
    if !state.dispatched {
        return;
    }
    if let Some(mut field) = main_world.get_resource_mut::<GpuFftField>() {
        field.dispatched = true;
    }
}

fn layout_spectrum() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: SYNTH.into(),
        entries: vec![
            uniform(0, FftSynthUniform::min_size().get()),
            storage_2d_write(1, TextureFormat::Rg32Float),
            storage_2d_write(2, TextureFormat::R32Float),
        ],
    }
}

fn layout_frame() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: SYNTH.into(),
        entries: vec![
            uniform(0, FftSynthUniform::min_size().get()),
            sampled_2d_unfilterable(3),
            sampled_2d_unfilterable(4),
            storage_2d_write(13, TextureFormat::Rg32Float),
            storage_2d_write(14, TextureFormat::Rg32Float),
            storage_2d_write(15, TextureFormat::Rg32Float),
            storage_2d_write(16, TextureFormat::Rg32Float),
        ],
    }
}

fn layout_ifft() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: SYNTH.into(),
        entries: vec![
            uniform(0, FftSynthUniform::min_size().get()),
            sampled_2d_unfilterable(5),
            sampled_2d_unfilterable(6),
            sampled_2d_unfilterable(7),
            sampled_2d_unfilterable(8),
            storage_2d_write(9, TextureFormat::Rg32Float),
            storage_2d_write(10, TextureFormat::Rg32Float),
            storage_2d_write(11, TextureFormat::Rg32Float),
            storage_2d_write(12, TextureFormat::Rg32Float),
        ],
    }
}

fn layout_write() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: SYNTH.into(),
        entries: vec![
            uniform(0, FftSynthUniform::min_size().get()),
            sampled_2d_unfilterable(5),
            sampled_2d_unfilterable(6),
            sampled_2d_unfilterable(7),
            sampled_2d_unfilterable(8),
            storage_2d_write(17, TextureFormat::Rgba16Float),
            storage_2d_write(18, TextureFormat::Rgba16Float),
        ],
    }
}

fn layout_mip() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor {
        label: SYNTH.into(),
        entries: vec![
            uniform(0, FftSynthUniform::min_size().get()),
            sampled_2d_unfilterable(19),
            storage_2d_write(20, TextureFormat::Rgba16Float),
            sampled_2d_unfilterable(21),
            storage_2d_write(22, TextureFormat::Rgba16Float),
        ],
    }
}

#[derive(Default)]
struct CascadeStages {
    spectrum: StagedUniform,
    frame: StagedUniform,
    rows: StagedUniform,
    cols: StagedUniform,
    write: StagedUniform,
    mips: Vec<StagedUniform>,
}

impl CascadeStages {
    fn stage(&self, index: usize) -> BindingResource<'_> {
        let staged = match index {
            SPECTRUM_STAGE => &self.spectrum,
            FRAME_STAGE => &self.frame,
            ROWS_STAGE => &self.rows,
            COLS_STAGE => &self.cols,
            WRITE_STAGE => &self.write,
            _ => &self.mips[index - MIP_STAGE],
        };
        staged.resource().expect("fft synth uniform staged")
    }
}

struct CascadePlanes<'a> {
    h0: &'a TextureView,
    omega: &'a TextureView,
    src: [&'a TextureView; 4],
    dst: [&'a TextureView; 4],
    displacement: TextureView,
    mips: Vec<TextureView>,
    disp_mips: Vec<TextureView>,
}

#[derive(Clone)]
struct BoundCascade {
    resolution: u32,
    h0: Handle<Image>,
    omega: Handle<Image>,
    src: [Handle<Image>; 4],
    dst: [Handle<Image>; 4],
    displacement: Handle<Image>,
    derivatives: Handle<Image>,
}

fn same_bindings(bound: &BoundCascade, cascade: &ExtractedCascade, resolution: u32) -> bool {
    bound.resolution == resolution
        && bound.h0 == cascade.h0
        && bound.omega == cascade.omega
        && bound.src == cascade.src
        && bound.dst == cascade.dst
        && bound.displacement == cascade.displacement
        && bound.derivatives == cascade.derivatives
}

fn plane(view: &TextureView) -> BindingResource<'_> {
    BindingResource::TextureView(view)
}

fn build_cascade_groups(
    device: &RenderDevice,
    pipeline_cache: &PipelineCache,
    stages: &CascadeStages,
    planes: &CascadePlanes<'_>,
    mip_count: usize,
) -> Vec<BindGroup> {
    let spectrum_layout = pipeline_cache.get_bind_group_layout(&layout_spectrum());
    let spectrum = bind_group(
        device,
        SYNTH,
        &spectrum_layout,
        &[
            BindGroupEntry { binding: 0, resource: stages.stage(SPECTRUM_STAGE) },
            BindGroupEntry { binding: 1, resource: plane(planes.h0) },
            BindGroupEntry { binding: 2, resource: plane(planes.omega) },
        ],
    );
    let frame_layout = pipeline_cache.get_bind_group_layout(&layout_frame());
    let frame = bind_group(
        device,
        SYNTH,
        &frame_layout,
        &[
            BindGroupEntry { binding: 0, resource: stages.stage(FRAME_STAGE) },
            BindGroupEntry { binding: 3, resource: plane(planes.h0) },
            BindGroupEntry { binding: 4, resource: plane(planes.omega) },
            BindGroupEntry { binding: 13, resource: plane(planes.src[0]) },
            BindGroupEntry { binding: 14, resource: plane(planes.src[1]) },
            BindGroupEntry { binding: 15, resource: plane(planes.src[2]) },
            BindGroupEntry { binding: 16, resource: plane(planes.src[3]) },
        ],
    );
    let ifft_layout = pipeline_cache.get_bind_group_layout(&layout_ifft());
    let rows = bind_group(
        device,
        SYNTH,
        &ifft_layout,
        &[
            BindGroupEntry { binding: 0, resource: stages.stage(ROWS_STAGE) },
            BindGroupEntry { binding: 5, resource: plane(planes.src[0]) },
            BindGroupEntry { binding: 6, resource: plane(planes.src[1]) },
            BindGroupEntry { binding: 7, resource: plane(planes.src[2]) },
            BindGroupEntry { binding: 8, resource: plane(planes.src[3]) },
            BindGroupEntry { binding: 9, resource: plane(planes.dst[0]) },
            BindGroupEntry { binding: 10, resource: plane(planes.dst[1]) },
            BindGroupEntry { binding: 11, resource: plane(planes.dst[2]) },
            BindGroupEntry { binding: 12, resource: plane(planes.dst[3]) },
        ],
    );
    let cols = bind_group(
        device,
        SYNTH,
        &ifft_layout,
        &[
            BindGroupEntry { binding: 0, resource: stages.stage(COLS_STAGE) },
            BindGroupEntry { binding: 5, resource: plane(planes.dst[0]) },
            BindGroupEntry { binding: 6, resource: plane(planes.dst[1]) },
            BindGroupEntry { binding: 7, resource: plane(planes.dst[2]) },
            BindGroupEntry { binding: 8, resource: plane(planes.dst[3]) },
            BindGroupEntry { binding: 9, resource: plane(planes.src[0]) },
            BindGroupEntry { binding: 10, resource: plane(planes.src[1]) },
            BindGroupEntry { binding: 11, resource: plane(planes.src[2]) },
            BindGroupEntry { binding: 12, resource: plane(planes.src[3]) },
        ],
    );
    let write_layout = pipeline_cache.get_bind_group_layout(&layout_write());
    let write = bind_group(
        device,
        SYNTH,
        &write_layout,
        &[
            BindGroupEntry { binding: 0, resource: stages.stage(WRITE_STAGE) },
            BindGroupEntry { binding: 5, resource: plane(planes.src[0]) },
            BindGroupEntry { binding: 6, resource: plane(planes.src[1]) },
            BindGroupEntry { binding: 7, resource: plane(planes.src[2]) },
            BindGroupEntry { binding: 8, resource: plane(planes.src[3]) },
            BindGroupEntry { binding: 17, resource: plane(&planes.displacement) },
            BindGroupEntry { binding: 18, resource: plane(&planes.mips[0]) },
        ],
    );
    let mip_layout = pipeline_cache.get_bind_group_layout(&layout_mip());
    let mips: Vec<BindGroup> = (0..mip_count)
        .map(|level| {
            bind_group(
                device,
                SYNTH,
                &mip_layout,
                &[
                    BindGroupEntry { binding: 0, resource: stages.stage(MIP_STAGE + level) },
                    BindGroupEntry { binding: 19, resource: plane(&planes.mips[level]) },
                    BindGroupEntry { binding: 20, resource: plane(&planes.mips[level + 1]) },
                    BindGroupEntry { binding: 21, resource: plane(&planes.disp_mips[level]) },
                    BindGroupEntry { binding: 22, resource: plane(&planes.disp_mips[level + 1]) },
                ],
            )
        })
        .collect();
    let mut groups = vec![spectrum, frame, rows, cols, write];
    groups.extend(mips);
    groups
}

#[derive(Resource, Default)]
struct GpuFftState {
    pipelines: Option<[CachedComputePipelineId; 5]>,
    stages: Vec<CascadeStages>,
    groups: Vec<Vec<BindGroup>>,
    bound: Vec<BoundCascade>,
    epoch_done: u32,
    dispatched: bool,
}

fn run_gpu_fft(
    mut state: ResMut<GpuFftState>,
    data: Res<ExtractedGpuFft>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    if !data.ready || data.cascades.is_empty() {
        return;
    }
    if state.pipelines.is_none() {
        let Some(shader) = data.shader.clone() else {
            return;
        };
        state.pipelines = Some([
            queue_compute(
                &pipeline_cache,
                SYNTH,
                shader.clone(),
                layout_spectrum(),
                "fft_synth_spectrum",
            ),
            queue_compute(
                &pipeline_cache,
                SYNTH,
                shader.clone(),
                layout_frame(),
                "fft_synth_frame",
            ),
            queue_compute(
                &pipeline_cache,
                SYNTH,
                shader.clone(),
                layout_ifft(),
                "fft_synth_ifft",
            ),
            queue_compute(
                &pipeline_cache,
                SYNTH,
                shader.clone(),
                layout_write(),
                "fft_synth_write",
            ),
            queue_compute(
                &pipeline_cache,
                SYNTH,
                shader,
                layout_mip(),
                "fft_synth_mip",
            ),
        ]);
    }
    let Some(ids) = state.pipelines else {
        return;
    };
    let [Some(spectrum), Some(frame), Some(ifft), Some(write), Some(mip)] =
        ids.map(|id| pipeline_cache.get_compute_pipeline(id))
    else {
        return;
    };
    let mut resolved: Vec<(ResolvedCascade<'_>, &ExtractedCascade)> = Vec::new();
    for cascade in data.cascades.iter() {
        let Some(planes) = ResolvedCascade::resolve(&images, cascade) else {
            return;
        };
        resolved.push((planes, cascade));
    }
    let Some((_, first)) = resolved.first() else {
        return;
    };
    let resolution = first.spectra.size as usize;
    let stages = mip_stages(resolution);
    let run_spectrum = state.epoch_done != data.epoch;

    if state.stages.len() != data.cascades.len() {
        state.stages = (0..data.cascades.len())
            .map(|_| CascadeStages {
                mips: vec![StagedUniform::default(); stages],
                ..default()
            })
            .collect();
        state.groups.clear();
        state.bound.clear();
    }
    for staged in state.stages.iter_mut() {
        if staged.mips.len() != stages {
            staged.mips = vec![StagedUniform::default(); stages];
        }
    }
    for (index, (planes, cascade)) in resolved.iter().enumerate() {
        let needs_rebind = state
            .bound
            .get(index)
            .is_none_or(|bound| !same_bindings(bound, cascade, first.spectra.size))
            || state
                .groups
                .get(index)
                .is_none_or(|groups| groups.len() != MIP_STAGE + stages);
        let staged = &mut state.stages[index];
        if run_spectrum {
            staged.spectrum.sync(&device, &queue, SYNTH, &cascade.spectra);
        }
        staged.frame.sync(&device, &queue, SYNTH, &cascade.frame);
        staged.rows.sync(&device, &queue, SYNTH, &cascade.rows);
        staged.cols.sync(&device, &queue, SYNTH, &cascade.cols);
        staged.write.sync(&device, &queue, SYNTH, &cascade.write);
        for (level, uniform) in cascade.mips.iter().enumerate() {
            staged.mips[level].sync(&device, &queue, SYNTH, uniform);
        }
        if needs_rebind {
            let views = planes.planes(mip_levels(resolution));
            let groups = build_cascade_groups(&device, &pipeline_cache, staged, &views, stages);
            set_slot(&mut state.groups, index, groups);
            set_slot(&mut state.bound, index, bound_of(cascade, first.spectra.size));
        }
    }

    let field = groups_for(first.spectra.size, SYNTH_WORKGROUP);
    let lines = first.spectra.size;
    let mut encoders = Vec::new();
    if run_spectrum {
        let mut spectral = begin_encoder(&device, SYNTH);
        {
            let mut pass = begin_pass(&mut spectral, SYNTH);
            for (index, _) in resolved.iter().enumerate() {
                dispatch_into(
                    &mut pass,
                    spectrum,
                    &state.groups[index][SPECTRUM_STAGE],
                    [field, field, 1],
                );
            }
        }
        encoders.push(spectral.finish());
    }
    let mut framed = begin_encoder(&device, SYNTH);
    {
        let mut pass = begin_pass(&mut framed, SYNTH);
        for (index, _) in resolved.iter().enumerate() {
            dispatch_into(
                &mut pass,
                frame,
                &state.groups[index][FRAME_STAGE],
                [field, field, 1],
            );
        }
    }
    {
        let mut pass = begin_pass(&mut framed, SYNTH);
        for (index, _) in resolved.iter().enumerate() {
            dispatch_into(&mut pass, ifft, &state.groups[index][ROWS_STAGE], [lines, 1, 1]);
        }
    }
    {
        let mut pass = begin_pass(&mut framed, SYNTH);
        for (index, _) in resolved.iter().enumerate() {
            dispatch_into(&mut pass, ifft, &state.groups[index][COLS_STAGE], [lines, 1, 1]);
        }
    }
    {
        let mut pass = begin_pass(&mut framed, SYNTH);
        for (index, _) in resolved.iter().enumerate() {
            dispatch_into(
                &mut pass,
                write,
                &state.groups[index][WRITE_STAGE],
                [field, field, 1],
            );
        }
    }
    for level in 0..stages {
        let mut pass = begin_pass(&mut framed, SYNTH);
        for (index, _) in resolved.iter().enumerate() {
            let blocks = groups_for(mip_target(lines >> level), SYNTH_WORKGROUP);
            dispatch_into(
                &mut pass,
                mip,
                &state.groups[index][MIP_STAGE + level],
                [blocks, blocks, 1],
            );
        }
    }
    encoders.push(framed.finish());
    queue.submit(encoders);
    state.epoch_done = data.epoch;
    state.dispatched = true;
}

struct ResolvedCascade<'a> {
    h0: &'a GpuImage,
    omega: &'a GpuImage,
    src: [&'a GpuImage; 4],
    dst: [&'a GpuImage; 4],
    displacement: &'a GpuImage,
    derivatives: &'a GpuImage,
}

impl<'a> ResolvedCascade<'a> {
    fn resolve(
        images: &'a RenderAssets<GpuImage>,
        cascade: &ExtractedCascade,
    ) -> Option<Self> {
        let src = [
            images.get(&cascade.src[0])?,
            images.get(&cascade.src[1])?,
            images.get(&cascade.src[2])?,
            images.get(&cascade.src[3])?,
        ];
        let dst = [
            images.get(&cascade.dst[0])?,
            images.get(&cascade.dst[1])?,
            images.get(&cascade.dst[2])?,
            images.get(&cascade.dst[3])?,
        ];
        Some(Self {
            h0: images.get(&cascade.h0)?,
            omega: images.get(&cascade.omega)?,
            src,
            dst,
            displacement: images.get(&cascade.displacement)?,
            derivatives: images.get(&cascade.derivatives)?,
        })
    }

    fn planes(&self, levels: u32) -> CascadePlanes<'_> {
        CascadePlanes {
            h0: &self.h0.texture_view,
            omega: &self.omega.texture_view,
            src: [
                &self.src[0].texture_view,
                &self.src[1].texture_view,
                &self.src[2].texture_view,
                &self.src[3].texture_view,
            ],
            dst: [
                &self.dst[0].texture_view,
                &self.dst[1].texture_view,
                &self.dst[2].texture_view,
                &self.dst[3].texture_view,
            ],
            displacement: plane_view(&self.displacement.texture, 0),
            mips: (0..levels).map(|level| plane_view(&self.derivatives.texture, level)).collect(),
            disp_mips: (0..levels)
                .map(|level| plane_view(&self.displacement.texture, level))
                .collect(),
        }
    }
}

fn bound_of(cascade: &ExtractedCascade, resolution: u32) -> BoundCascade {
    BoundCascade {
        resolution,
        h0: cascade.h0.clone(),
        omega: cascade.omega.clone(),
        src: cascade.src.clone(),
        dst: cascade.dst.clone(),
        displacement: cascade.displacement.clone(),
        derivatives: cascade.derivatives.clone(),
    }
}

fn set_slot<T>(slots: &mut Vec<T>, index: usize, value: T) {
    if index < slots.len() {
        slots[index] = value;
    } else {
        slots.push(value);
    }
}

#[derive(Resource)]
struct GpuFftShader(Handle<Shader>);

pub struct GpuFftPlugin;

impl Plugin for GpuFftPlugin {
    fn build(&self, app: &mut App) {
        let shader = app
            .world()
            .resource::<AssetServer>()
            .load(FFT_SYNTH_SHADER_PATH);
        app.insert_resource(GpuFftShader(shader))
            .init_resource::<GpuFftField>()
            .add_systems(
                Update,
                (
                    prepare_gpu_fft,
                    sync_gpu_fft_spectrum,
                    advance_gpu_fft_time,
                    publish_gpu_fft,
                )
                    .chain(),
            );
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<GpuFftState>()
            .init_resource::<ExtractedGpuFft>()
            .add_systems(ExtractSchedule, (extract_gpu_fft, sync_gpu_fft_dispatched))
            .add_systems(
                Render,
                run_gpu_fft.in_set(RenderSystems::PrepareResources),
            );
    }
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
            choppiness: 0.9,
            min_wavelength: NO_BAND.0,
            max_wavelength: NO_BAND.1,
        }
    }

    fn live_cascade(speed: f32) -> WindSpectrum {
        FftCascade::MID.spectrum(&SurfaceForcing {
            wind_speed: speed,
            wind_direction: Vec2::X,
            ..default()
        }, 32)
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
            "0.5 * dk",
            "fft_pack(h, dx)",
            "fft_pack(dz, sx)",
            "fft_pack(sz, jxx)",
            "fft_pack(jzz, jxz)",
            "-lam * kx * inv_k * ih",
            "-lam * ky * inv_k * ih",
            "(1.0 + jxx) * (1.0 + jzz) - jxz * jxz",
            "max(1.0 - jacobian, 0.0)",
            "fft_bitrev",
            "smoothstep",
            "fft_synth_mip",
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
    fn the_stockham_line_matches_the_naive_dft() {
        let n = 16;
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        let mut state = 7u32;
        for slot in &mut re {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *slot = state as f32 / u32::MAX as f32 - 0.5;
        }
        state = 41u32;
        for slot in &mut im {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *slot = state as f32 / u32::MAX as f32 - 0.5;
        }
        let mut want_re = vec![0.0f32; n];
        let mut want_im = vec![0.0f32; n];
        for out in 0..n {
            for (index, (source_re, source_im)) in
                re.iter().zip(im.iter()).enumerate().take(n)
            {
                let angle = TAU * (out * index) as f32 / n as f32;
                let (w_sin, w_cos) = angle.sin_cos();
                want_re[out] += source_re * w_cos - source_im * w_sin;
                want_im[out] += source_re * w_sin + source_im * w_cos;
            }
        }
        dif_line(&mut re, &mut im);
        let mut worst = 0.0f32;
        for out in 0..n {
            let at = bitrev(out, 4);
            worst = worst.max((re[at] - want_re[out]).abs() + (im[at] - want_im[out]).abs());
        }
        assert!(worst < 1.0e-3, "decimation-in-frequency drift: {worst}");
    }

    fn transform(field: &[C], n: usize) -> Vec<C> {
        let mut re = field.iter().map(|c| c.re).collect::<Vec<_>>();
        let mut im = field.iter().map(|c| c.im).collect::<Vec<_>>();
        dif_fft2(&mut re, &mut im, n);
        let scale = 1.0 / (n * n) as f32;
        (0..n * n)
            .map(|i| C {
                re: re[i] * scale,
                im: im[i] * scale,
            })
            .collect()
    }

    #[test]
    fn the_packed_inverse_matches_the_direct_sum() {
        let spec = live_cascade(12.0);
        let n = spec.resolution;
        let spectra = frame_spectra(&spec, 1.7, 5);
        let height = transform(&spectra.h, n);
        let dx = transform(&spectra.dx, n);
        let dz = transform(&spectra.dz, n);
        let sx = transform(&spectra.sx, n);
        let sz = transform(&spectra.sz, n);
        let jxx = transform(&spectra.jxx, n);
        let jzz = transform(&spectra.jzz, n);
        let jxz = transform(&spectra.jxz, n);
        let live = synthesize_live(&spec, 1.7, 5);
        let bits = n.trailing_zeros();
        let mut worst = 0.0f32;
        for iz in 0..n {
            for ix in 0..n {
                let index = iz * n + ix;
                let src = bitrev(iz, bits) * n + bitrev(ix, bits);
                let jacobian = (1.0 + jxx[src].re) * (1.0 + jzz[src].re) - jxz[src].re * jxz[src].re;
                let want = [dx[src].re, height[src].re, dz[src].re, jacobian];
                for channel in 0..4 {
                    worst = worst.max((live.displacement[index][channel] - want[channel]).abs());
                }
                worst = worst.max((live.derivatives[index][0] - sx[src].re).abs());
                worst = worst.max((live.derivatives[index][1] - sz[src].re).abs());
            }
        }
        assert!(
            worst < 1.0e-4,
            "the four packed inverse transforms drift: {worst}"
        );
    }

    #[test]
    fn the_jacobian_folds_only_when_choppy() {
        let flat = live_cascade(12.0);
        let mut calm = flat;
        calm.choppiness = 0.0;
        let smooth = synthesize_live(&calm, 2.0, 5);
        assert!(
            smooth
                .displacement
                .iter()
                .all(|texel| (texel[3] - 1.0).abs() < 1.0e-5),
            "unchopped waves must have a unit Jacobian"
        );
        assert!(
            smooth.derivatives.iter().all(|texel| texel[2] < 1.0e-4),
            "unchopped waves must not report folding"
        );
        let folded = synthesize_live(&flat, 2.0, 5);
        assert!(
            folded.derivatives.iter().any(|texel| texel[2] > 0.05),
            "choppy waves must fold somewhere"
        );
    }

    #[test]
    fn the_live_field_loops_with_the_spectrum() {
        let mut spec = live_cascade(12.0);
        spec.loop_period = 24.0;
        let start = synthesize_live(&spec, 0.0, 5);
        let looped = synthesize_live(&spec, spec.loop_period, 5);
        let worst = start
            .displacement
            .iter()
            .zip(looped.displacement.iter())
            .fold(0.0f32, |acc, (a, b)| {
                acc.max((a[0] - b[0]).abs().max((a[1] - b[1]).abs()))
            });
        assert!(worst < 1.0e-3, "loop wrap drift: {worst}");
    }

    #[test]
    fn the_live_field_energy_tracks_its_band() {
        let spec = FftCascade::SWELL.spectrum(
            &SurfaceForcing {
                wind_speed: 12.0,
                wind_direction: Vec2::X,
                ..default()
            },
            64,
        );
        let expected = spectrum_variance(&spec);
        let mut total = 0.0;
        for seed in 0..8u32 {
            let field = synthesize_live(&spec, 3.0, seed * 7919 + 7);
            let mean = field.displacement.iter().map(|t| t[1]).sum::<f32>() / 4096.0;
            total += field
                .displacement
                .iter()
                .map(|t| (t[1] - mean) * (t[1] - mean))
                .sum::<f32>()
                / 4096.0;
        }
        let variance = total / 8.0;
        assert!(
            (variance - expected).abs() / expected < 0.4,
            "band-limited Parseval: field {variance} vs spectrum {expected}"
        );
    }

    #[test]
    fn the_cascades_split_the_spectrum_by_scale() {
        let forcing = SurfaceForcing {
            wind_speed: 12.0,
            wind_direction: Vec2::X,
            ..default()
        };
        let swell = spectrum_variance(&FftCascade::SWELL.spectrum(&forcing, 64));
        let mid = spectrum_variance(&FftCascade::MID.spectrum(&forcing, 64));
        let capillary = spectrum_variance(&FftCascade::CAPILLARY.spectrum(&forcing, 64));
        assert!(
            swell > mid && mid > capillary,
            "energy must fall with scale: {swell} {mid} {capillary}"
        );
        assert!(capillary > 0.0, "the capillary cascade must not be empty");
    }

    #[test]
    fn the_box_downsample_halves_the_tile() {
        let source: Vec<[f32; 4]> = (0..16).map(|i| [i as f32, 0.0, 0.0, 0.0]).collect();
        let half = downsample_box(&source, 4, 4);
        assert_eq!(half.len(), 4);
        assert_eq!(half[0], [2.5, 0.0, 0.0, 0.0]);
        assert_eq!(half[3], [12.5, 0.0, 0.0, 0.0]);
        assert_eq!(downsample_box(&source, 3, 3).len(), 1);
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

    fn bindings(layout: BindGroupLayoutDescriptor) -> Vec<u32> {
        layout.entries.iter().map(|entry| entry.binding).collect()
    }

    #[test]
    fn the_synth_uniform_matches_the_shader_struct() {
        assert_eq!(FftSynthUniform::min_size().get(), 64);
        let source = include_str!("../shaders/water/fft_synth.wesl");
        for field in [
            "size:",
            "tile_size:",
            "wind_speed:",
            "wind_angle:",
            "gamma:",
            "loop_period:",
            "time:",
            "seed:",
            "axis:",
            "mip:",
            "choppiness:",
            "min_wavelength:",
            "max_wavelength:",
        ] {
            assert!(
                source.contains(field),
                "fft_synth.wesl is missing the `{field}` field"
            );
        }
    }

    #[test]
    fn every_synth_layout_binding_exists_in_the_shader() {
        let source = include_str!("../shaders/water/fft_synth.wesl");
        let layouts = [
            layout_spectrum(),
            layout_frame(),
            layout_ifft(),
            layout_write(),
            layout_mip(),
        ];
        for layout in layouts {
            for binding in bindings(layout) {
                assert!(
                    source.contains(&format!("@binding({binding})")),
                    "fft_synth.wesl declares no binding {binding}"
                );
            }
        }
    }

    #[test]
    fn the_mip_ladder_halves_down_to_one_texel() {
        assert_eq!(mip_levels(256), 9);
        assert_eq!(mip_stages(256), 8);
        let mut width = 256u32;
        for level in 0..mip_stages(256) {
            assert_eq!(width, 256 >> level);
            let target = mip_target(width);
            assert!(target * 2 >= width, "level {level} must halve the source");
            width = target;
        }
        assert_eq!(width, 1);
        assert_eq!(mip_target(1), 1);
    }

    #[test]
    fn the_synthesizer_takes_only_power_of_two_grids() {
        assert!(synth_supported(128));
        assert!(synth_supported(256));
        assert!(
            !synth_supported(512),
            "the shader's workgroup storage stops at 256 lines"
        );
        assert!(!synth_supported(96));
        assert!(!synth_supported(4));
    }

    #[test]
    fn the_live_cascades_stack_from_swell_to_capillary() {
        assert!(FftCascade::SWELL.tile_size > FftCascade::MID.tile_size);
        assert!(FftCascade::MID.tile_size > FftCascade::CAPILLARY.tile_size);
        assert!(FftCascade::SWELL.min_wavelength > FftCascade::MID.max_wavelength);
        assert!(FftCascade::MID.min_wavelength > FftCascade::CAPILLARY.max_wavelength);
        for cascade in [FftCascade::SWELL, FftCascade::MID, FftCascade::CAPILLARY] {
            assert_eq!(
                cascade.loop_period, 0.0,
                "live cascades run exact frequencies, not loop-quantized ones"
            );
            assert!(cascade.fade_start < cascade.fade_end);
            assert!(cascade.wind_gain > 0.0);
        }
    }

    #[test]
    fn the_uniform_carries_the_cascade_band() {
        let forcing = SurfaceForcing {
            wind_speed: 14.0,
            wind_direction: Vec2::Y,
            ..Default::default()
        };
        let uniform = synth_uniform(&FftCascade::MID, 128, &forcing, 3.5);
        assert_eq!(uniform.size, 128);
        assert_eq!(uniform.tile_size, FftCascade::MID.tile_size);
        assert_eq!(uniform.seed, FftCascade::MID.seed);
        assert_eq!(uniform.time, 3.5);
        assert!((uniform.wind_speed - 14.0 * FftCascade::MID.wind_gain).abs() < 1.0e-6);
        assert!((uniform.choppiness - FftCascade::MID.choppiness).abs() < 1.0e-6);
        assert_eq!(uniform.loop_period, 0.0);
    }
}
