const FFT_MAX: u32 = 256u;
const FFT_TAU: f32 = 6.2831853;

struct FftSynth {
    size: u32,
    tile_size: f32,
    wind_speed: f32,
    wind_angle: f32,
    gamma: f32,
    loop_period: f32,
    time: f32,
    seed: u32,
    axis: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
}

@group(0) @binding(0)
var<uniform> fs: FftSynth;

@group(0) @binding(1)
var fft_h0_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(2)
var fft_omega_out: texture_storage_2d<r32float, write>;

@group(0) @binding(3)
var fft_h0_read: texture_2d<f32>;

@group(0) @binding(4)
var fft_omega_read: texture_2d<f32>;

@group(0) @binding(5)
var fft_src_a: texture_2d<f32>;

@group(0) @binding(6)
var fft_src_b: texture_2d<f32>;

@group(0) @binding(7)
var fft_src_c: texture_2d<f32>;

@group(0) @binding(8)
var fft_dst_a_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(9)
var fft_dst_b_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(10)
var fft_dst_c_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(11)
var fft_out_height: texture_storage_2d<r32float, write>;

@group(0) @binding(12)
var fft_out_derivs: texture_storage_2d<rg32float, write>;

@group(0) @binding(13)
var fft_src_a_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(14)
var fft_src_b_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(15)
var fft_src_c_out: texture_storage_2d<rg32float, write>;

var<workgroup> fft_hr: array<f32, FFT_MAX>;
var<workgroup> fft_hi: array<f32, FFT_MAX>;
var<workgroup> fft_xr: array<f32, FFT_MAX>;
var<workgroup> fft_xi: array<f32, FFT_MAX>;
var<workgroup> fft_yr: array<f32, FFT_MAX>;
var<workgroup> fft_yi: array<f32, FFT_MAX>;

fn fft_k(index: u32) -> f32 {
    let n = i32(fs.size);
    let i = i32(index);
    let wrapped = select(i, i - n, i > n / 2);
    return f32(wrapped) * FFT_TAU / fs.tile_size;
}

fn fft_omega_at(kx: f32, ky: f32) -> f32 {
    let delta = FFT_TAU / fs.loop_period;
    let omega = sqrt(9.81 * sqrt(kx * kx + ky * ky));
    return max(round(omega / delta), 1.0) * delta;
}

fn fft_phillips(kx: f32, ky: f32) -> f32 {
    let k2 = kx * kx + ky * ky;
    if (k2 < 1.0e-12 || fs.wind_speed <= 0.0) {
        return 0.0;
    }
    let k = sqrt(k2);
    let align = (kx * cos(fs.wind_angle) + ky * sin(fs.wind_angle)) / k;
    if (align <= 0.0) {
        return 0.0;
    }
    let length_scale = fs.wind_speed * fs.wind_speed / 9.81;
    let inv_kl = 1.0 / (k * length_scale);
    let phillips = 0.008 * exp(-(inv_kl * inv_kl)) / (k2 * k2) * align * align;
    let peak_omega = 0.74 * 9.81 / fs.wind_speed;
    let peak_k = peak_omega * peak_omega / 9.81;
    let shift = sqrt(k / peak_k) - 1.0;
    let enhancement = exp(-(shift * shift) / (2.0 * 0.07 * 0.07));
    return phillips * pow(fs.gamma, enhancement);
}

fn fft_hash_unit(seed: u32) -> f32 {
    var h = seed;
    h = h ^ (h >> 16u);
    h = h * 0x7FEB352Du;
    h = h ^ (h >> 15u);
    h = h ^ (h >> 13u);
    return f32(h & 0xFFFFu) / 65536.0;
}

fn fft_gaussian(seed: u32) -> vec2<f32> {
    let u1 = max(fft_hash_unit(seed), 1.0e-6);
    let u2 = fft_hash_unit(seed ^ 0x9E3779B9u);
    let radius = sqrt(-2.0 * log(u1));
    return radius * vec2<f32>(cos(FFT_TAU * u2), sin(FFT_TAU * u2));
}

@compute @workgroup_size(8, 8)
fn fft_synth_spectrum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fs.size || gid.y >= fs.size) {
        return;
    }
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let kx = fft_k(gid.x);
    let ky = fft_k(gid.y);
    let p = fft_phillips(kx, ky);
    let dk = FFT_TAU / fs.tile_size;
    let amp = sqrt(0.125) * dk * f32(fs.size) * f32(fs.size) * sqrt(p);
    let g = fft_gaussian(bitcast<u32>(gid.y * fs.size + gid.x) ^ (fs.seed * 0x9E3779B1u));
    textureStore(fft_h0_out, cell, vec4<f32>(g.x * amp, g.y * amp, 0.0, 0.0));
    textureStore(fft_omega_out, cell, vec4<f32>(fft_omega_at(kx, ky), 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn fft_synth_frame(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fs.size || gid.y >= fs.size) {
        return;
    }
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let mirror = vec2<i32>(
        i32((fs.size - gid.x) % fs.size),
        i32((fs.size - gid.y) % fs.size),
    );
    let h0 = textureLoad(fft_h0_read, cell, 0).xy;
    let h1 = textureLoad(fft_h0_read, mirror, 0).xy;
    let omega = textureLoad(fft_omega_read, cell, 0).x;
    let sn = sin(omega * fs.time);
    let cs = cos(omega * fs.time);
    let h0re = h0.x;
    let h0im = h0.y;
    let h1re = h1.x;
    let h1im = h1.y;
    let h_re = h0re * cs - h0im * sn + h1re * cs - h1im * sn;
    let h_im = h0re * sn + h0im * cs - h1re * sn - h1im * cs;
    let kx = fft_k(gid.x);
    let ky = fft_k(gid.y);
    let kill_x = gid.x == fs.size / 2u;
    let kill_y = gid.y == fs.size / 2u;
    let dx_re = select(0.0, -kx * h_im, !kill_x);
    let dx_im = select(0.0, kx * h_re, !kill_x);
    let dy_re = select(0.0, -ky * h_im, !kill_y);
    let dy_im = select(0.0, ky * h_re, !kill_y);
    textureStore(fft_src_a_out, cell, vec4<f32>(h_re, dx_re, 0.0, 0.0));
    textureStore(fft_src_b_out, cell, vec4<f32>(h_im, dx_im, 0.0, 0.0));
    textureStore(fft_src_c_out, cell, vec4<f32>(dy_re, dy_im, 0.0, 0.0));
}

@compute @workgroup_size(256)
fn fft_synth_ifft(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let n = fs.size;
    let line = wg.x;
    let i = lid;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var c = vec4<f32>(0.0);
    if (i < n) {
        let at = select(vec2<i32>(i32(line), i32(i)), vec2<i32>(i32(i), i32(line)), fs.axis == 1u);
        a = textureLoad(fft_src_a, at, 0);
        b = textureLoad(fft_src_b, at, 0);
        c = textureLoad(fft_src_c, at, 0);
    }
    fft_hr[i] = a.x;
    fft_hi[i] = b.x;
    fft_xr[i] = a.y;
    fft_xi[i] = b.y;
    fft_yr[i] = c.x;
    fft_yi[i] = c.y;
    workgroupBarrier();
    var len = n;
    loop {
        if (len < 2u) {
            break;
        }
        let half = len / 2u;
        if (i < n / 2u) {
            let k = i % half;
            let j = (i / half) * len + k;
            let angle = FFT_TAU * f32(k) / f32(len);
            let tw = vec2<f32>(cos(angle), sin(angle));
            let ur = fft_hr[j];
            let ui = fft_hi[j];
            let vr = fft_hr[j + half];
            let vi = fft_hi[j + half];
            fft_hr[j] = ur + vr;
            fft_hi[j] = ui + vi;
            let dr = ur - vr;
            let di = ui - vi;
            fft_hr[j + half] = dr * tw.x - di * tw.y;
            fft_hi[j + half] = dr * tw.y + di * tw.x;
            let xr = fft_xr[j];
            let xi = fft_xi[j];
            let wr = fft_xr[j + half];
            let wi = fft_xi[j + half];
            fft_xr[j] = xr + wr;
            fft_xi[j] = xi + wi;
            let er = xr - wr;
            let ei = xi - wi;
            fft_xr[j + half] = er * tw.x - ei * tw.y;
            fft_xi[j + half] = er * tw.y + ei * tw.x;
            let yr = fft_yr[j];
            let yi = fft_yi[j];
            let zr = fft_yr[j + half];
            let zi = fft_yi[j + half];
            fft_yr[j] = yr + zr;
            fft_yi[j] = yi + zi;
            let fr = yr - zr;
            let fi = yi - zi;
            fft_yr[j + half] = fr * tw.x - fi * tw.y;
            fft_yi[j + half] = fr * tw.y + fi * tw.x;
        }
        workgroupBarrier();
        len = half;
    }
    if (i < n) {
        let at = select(vec2<i32>(i32(line), i32(i)), vec2<i32>(i32(i), i32(line)), fs.axis == 1u);
        textureStore(fft_dst_a_out, at, vec4<f32>(fft_hr[i], fft_xr[i], 0.0, 0.0));
        textureStore(fft_dst_b_out, at, vec4<f32>(fft_hi[i], fft_xi[i], 0.0, 0.0));
        textureStore(fft_dst_c_out, at, vec4<f32>(fft_yr[i], fft_yi[i], 0.0, 0.0));
    }
}

fn fft_bitrev(value: u32) -> u32 {
    var bits = 0u;
    var m = fs.size;
    loop {
        if (m <= 1u) {
            break;
        }
        m = m >> 1u;
        bits = bits + 1u;
    }
    return bitcast<u32>(reverseBits(bitcast<i32>(value))) >> (32u - bits);
}

@compute @workgroup_size(8, 8)
fn fft_synth_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= fs.size || gid.y >= fs.size) {
        return;
    }
    let cell = vec2<i32>(i32(gid.x), i32(gid.y));
    let src = vec2<i32>(i32(fft_bitrev(gid.x)), i32(fft_bitrev(gid.y)));
    let scale = 1.0 / (f32(fs.size) * f32(fs.size));
    let a = textureLoad(fft_src_a, src, 0);
    let c = textureLoad(fft_src_c, src, 0);
    textureStore(fft_out_height, cell, vec4<f32>(a.x * scale, 0.0, 0.0, 0.0));
    textureStore(fft_out_derivs, cell, vec4<f32>(a.y * scale, c.x * scale, 0.0, 0.0));
}
