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
    mip: u32,
    choppiness: f32,
    min_wavelength: f32,
    max_wavelength: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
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
var fft_src_d: texture_2d<f32>;

@group(0) @binding(9)
var fft_dst_a_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(10)
var fft_dst_b_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(11)
var fft_dst_c_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(12)
var fft_dst_d_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(13)
var fft_src_a_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(14)
var fft_src_b_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(15)
var fft_src_c_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(16)
var fft_src_d_out: texture_storage_2d<rg32float, write>;

@group(0) @binding(17)
var fft_out_displacement: texture_storage_2d<rgba16float, write>;

@group(0) @binding(18)
var fft_out_derivs: texture_storage_2d<rgba16float, write>;

@group(0) @binding(19)
var fft_mip_src: texture_2d<f32>;

@group(0) @binding(20)
var fft_mip_dst: texture_storage_2d<rgba16float, write>;

@group(0) @binding(21)
var fft_disp_mip_src: texture_2d<f32>;

@group(0) @binding(22)
var fft_disp_mip_dst: texture_storage_2d<rgba16float, write>;

var<workgroup> fft_ab: array<vec4<f32>, FFT_MAX>;
var<workgroup> fft_cd: array<vec4<f32>, FFT_MAX>;

fn fft_k(index: u32) -> f32 {
    let n = i32(fs.size);
    let i = i32(index);
    let wrapped = select(i, i - n, i > n / 2);
    return f32(wrapped) * FFT_TAU / fs.tile_size;
}

fn fft_omega_at(kx: f32, ky: f32) -> f32 {
    let omega = sqrt(9.81 * sqrt(kx * kx + ky * ky));
    if (fs.loop_period <= 0.0) {
        return omega;
    }
    let delta = FFT_TAU / fs.loop_period;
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
    let wavelength = FFT_TAU / k;
    let floor_nm = max(fs.min_wavelength, 1.0e-3);
    let band = smoothstep(floor_nm * 0.6, floor_nm * 1.4, wavelength)
        * (1.0 - smoothstep(fs.max_wavelength * 0.6, fs.max_wavelength * 1.4, wavelength));
    return phillips * pow(fs.gamma, enhancement) * band;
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

fn fft_pack(real: vec2<f32>, imag: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(real.x - imag.y, real.y + imag.x);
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
    let amp = 0.5 * dk * f32(fs.size) * f32(fs.size) * sqrt(p);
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
    let h = vec2<f32>(h_re, h_im);
    let ih = vec2<f32>(-h_im, h_re);
    let kx = fft_k(gid.x);
    let ky = fft_k(gid.y);
    let k = sqrt(kx * kx + ky * ky);
    let inv_k = select(0.0, 1.0 / k, k > 1.0e-4);
    let lam = fs.choppiness;
    let kill_x = gid.x == fs.size / 2u;
    let kill_y = gid.y == fs.size / 2u;
    let sx = select(vec2<f32>(0.0), kx * ih, !kill_x);
    let sz = select(vec2<f32>(0.0), ky * ih, !kill_y);
    let dx = select(vec2<f32>(0.0), -lam * kx * inv_k * ih, !kill_x);
    let dz = select(vec2<f32>(0.0), -lam * ky * inv_k * ih, !kill_y);
    let jxx = (lam * kx * kx * inv_k) * h;
    let jzz = (lam * ky * ky * inv_k) * h;
    let jxz = select(vec2<f32>(0.0), (lam * kx * ky * inv_k) * h, !kill_x && !kill_y);
    let g0 = fft_pack(h, dx);
    let g1 = fft_pack(dz, sx);
    let g2 = fft_pack(sz, jxx);
    let g3 = fft_pack(jzz, jxz);
    textureStore(fft_src_a_out, cell, vec4<f32>(g0.x, g0.y, 0.0, 0.0));
    textureStore(fft_src_b_out, cell, vec4<f32>(g1.x, g1.y, 0.0, 0.0));
    textureStore(fft_src_c_out, cell, vec4<f32>(g2.x, g2.y, 0.0, 0.0));
    textureStore(fft_src_d_out, cell, vec4<f32>(g3.x, g3.y, 0.0, 0.0));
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
    if (i < n) {
        let at = select(vec2<i32>(i32(line), i32(i)), vec2<i32>(i32(i), i32(line)), fs.axis == 1u);
        a = textureLoad(fft_src_a, at, 0);
        b = textureLoad(fft_src_b, at, 0);
    }
    fft_ab[i] = vec4<f32>(a.x, a.y, b.x, b.y);
    if (i < n) {
        let at = select(vec2<i32>(i32(line), i32(i)), vec2<i32>(i32(i), i32(line)), fs.axis == 1u);
        a = textureLoad(fft_src_c, at, 0);
        b = textureLoad(fft_src_d, at, 0);
    }
    fft_cd[i] = vec4<f32>(a.x, a.y, b.x, b.y);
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
            let u = fft_ab[j];
            let v = fft_ab[j + half];
            let dr = vec2<f32>(u.x - v.x, u.z - v.z);
            let di = vec2<f32>(u.y - v.y, u.w - v.w);
            fft_ab[j] = u + v;
            fft_ab[j + half] = vec4<f32>(
                dr.x * tw.x - di.x * tw.y,
                dr.x * tw.y + di.x * tw.x,
                dr.y * tw.x - di.y * tw.y,
                dr.y * tw.y + di.y * tw.x,
            );
            let p = fft_cd[j];
            let q = fft_cd[j + half];
            let er = vec2<f32>(p.x - q.x, p.z - q.z);
            let ei = vec2<f32>(p.y - q.y, p.w - q.w);
            fft_cd[j] = p + q;
            fft_cd[j + half] = vec4<f32>(
                er.x * tw.x - ei.x * tw.y,
                er.x * tw.y + ei.x * tw.x,
                er.y * tw.x - ei.y * tw.y,
                er.y * tw.y + ei.y * tw.x,
            );
        }
        workgroupBarrier();
        len = half;
    }
    if (i < n) {
        let at = select(vec2<i32>(i32(line), i32(i)), vec2<i32>(i32(i), i32(line)), fs.axis == 1u);
        let u = fft_ab[i];
        let p = fft_cd[i];
        textureStore(fft_dst_a_out, at, vec4<f32>(u.x, u.y, 0.0, 0.0));
        textureStore(fft_dst_b_out, at, vec4<f32>(u.z, u.w, 0.0, 0.0));
        textureStore(fft_dst_c_out, at, vec4<f32>(p.x, p.y, 0.0, 0.0));
        textureStore(fft_dst_d_out, at, vec4<f32>(p.z, p.w, 0.0, 0.0));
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
    let a = textureLoad(fft_src_a, src, 0) * scale;
    let b = textureLoad(fft_src_b, src, 0) * scale;
    let c = textureLoad(fft_src_c, src, 0) * scale;
    let d = textureLoad(fft_src_d, src, 0) * scale;
    let dy = a.x;
    let dx = a.y;
    let dz = b.x;
    let sx = b.y;
    let sz = c.x;
    let jxx = c.y;
    let jzz = d.x;
    let jxz = d.y;
    let jacobian = (1.0 + jxx) * (1.0 + jzz) - jxz * jxz;
    textureStore(fft_out_displacement, cell, vec4<f32>(dx, dy, dz, jacobian));
    textureStore(fft_out_derivs, cell, vec4<f32>(sx, sz, max(1.0 - jacobian, 0.0), 0.0));
}

@compute @workgroup_size(8, 8)
fn fft_synth_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = max(fs.size >> fs.mip, 1u);
    let span = (width + 1u) / 2u;
    if (gid.x >= span || gid.y >= span) {
        return;
    }
    let last = i32(width - 1u);
    let x0 = i32(gid.x * 2u);
    let y0 = i32(gid.y * 2u);
    let x1 = min(x0 + 1, last);
    let y1 = min(y0 + 1, last);
    let a = textureLoad(fft_mip_src, vec2<i32>(x0, y0), 0);
    let b = textureLoad(fft_mip_src, vec2<i32>(x1, y0), 0);
    let c = textureLoad(fft_mip_src, vec2<i32>(x0, y1), 0);
    let d = textureLoad(fft_mip_src, vec2<i32>(x1, y1), 0);
    textureStore(fft_mip_dst, vec2<i32>(i32(gid.x), i32(gid.y)), (a + b + c + d) * 0.25);
    let da = textureLoad(fft_disp_mip_src, vec2<i32>(x0, y0), 0);
    let db = textureLoad(fft_disp_mip_src, vec2<i32>(x1, y0), 0);
    let dc = textureLoad(fft_disp_mip_src, vec2<i32>(x0, y1), 0);
    let dd = textureLoad(fft_disp_mip_src, vec2<i32>(x1, y1), 0);
    textureStore(fft_disp_mip_dst, vec2<i32>(i32(gid.x), i32(gid.y)), (da + db + dc + dd) * 0.25);
}
