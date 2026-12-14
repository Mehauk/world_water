use bevy::prelude::*;

pub const FBM_OCTAVES: u32 = 4;

pub fn prepass_size(viewport: UVec2, scale: f32) -> UVec2 {
    UVec2::new(
        ((viewport.x as f32 * scale).floor() as i32).max(1) as u32,
        ((viewport.y as f32 * scale).floor() as i32).max(1) as u32,
    )
}

pub fn wider_tan_half(main_tan: f32, viewport_px: u32, max_disp_px: f32) -> f32 {
    main_tan * (1.0 + max_disp_px / (viewport_px as f32 * 0.5))
}

pub fn remap_ndc(ndc: Vec2, main_tan: f32, wide_tan: f32) -> Vec2 {
    ndc * (main_tan / wide_tan) * 0.5 + Vec2::splat(0.5)
}

pub fn unproject(
    ndc: Vec2,
    view_depth: f32,
    cam_pos: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    cam_fwd: Vec3,
    tan_half: Vec2,
) -> Vec3 {
    cam_pos
        + cam_fwd * view_depth
        + cam_right * (ndc.x * tan_half.x * view_depth)
        + cam_up * (ndc.y * tan_half.y * view_depth)
}

pub fn normal_from_gradient(gradient: Vec2) -> Vec3 {
    vec3(-gradient.x, 1.0, -gradient.y).normalize()
}

pub fn depth_to_view_depth(ndc_depth: f32, near: f32, far: f32) -> f32 {
    near * far / (near + ndc_depth * (far - near))
}

pub fn pixel_footprint(view_depth: f32, wide_tan: f32, aspect: f32, size: UVec2) -> Vec2 {
    vec2(
        2.0 * wide_tan * aspect * view_depth / size.x as f32,
        2.0 * wide_tan * view_depth / size.y as f32,
    )
}

fn hash2(x: i32, y: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h ^= h >> 13;
    (h & 0xFFFF) as f32 / 32768.0 - 1.0
}

fn value_noise(p: Vec2) -> f32 {
    let x0 = p.x.floor();
    let y0 = p.y.floor();
    let fx = p.x - x0;
    let fy = p.y - y0;
    let a = hash2(x0 as i32, y0 as i32);
    let b = hash2(x0 as i32 + 1, y0 as i32);
    let c = hash2(x0 as i32, y0 as i32 + 1);
    let d = hash2(x0 as i32 + 1, y0 as i32 + 1);
    (a + (b - a) * fx) * (1.0 - fy) + (c + (d - c) * fx) * fy
}

pub fn fbm_displacement(p: Vec2, flow: Vec2, time: f32) -> f32 {
    let advected = p + flow * time;
    let mut sum = 0.0;
    let mut amplitude = 0.5;
    let mut frequency = 1.0;
    for _ in 0..FBM_OCTAVES {
        sum += amplitude * value_noise(advected * frequency);
        amplitude *= 0.5;
        frequency *= 2.0;
    }
    sum
}

#[derive(Clone, Debug)]
pub struct DisplacementField {
    pub width: u32,
    pub height: u32,
    values: Vec<Vec2>,
}

impl DisplacementField {
    pub fn new(size: UVec2) -> Self {
        Self {
            width: size.x.max(1),
            height: size.y.max(1),
            values: vec![Vec2::ZERO; (size.x.max(1) * size.y.max(1)) as usize],
        }
    }

    pub fn clear(&mut self) {
        self.values.iter_mut().for_each(|v| *v = Vec2::ZERO);
    }

    pub fn add(&mut self, texel: UVec2, value: Vec2) {
        if texel.x < self.width && texel.y < self.height {
            let here = texel.y * self.width + texel.x;
            self.values[here as usize] += value;
        }
    }

    pub fn get(&self, texel: UVec2) -> Vec2 {
        if texel.x < self.width && texel.y < self.height {
            self.values[(texel.y * self.width + texel.x) as usize]
        } else {
            Vec2::ZERO
        }
    }

    pub fn gradient(&self, texel: UVec2) -> Vec2 {
        let left = self.get(UVec2::new(texel.x.saturating_sub(1), texel.y));
        let right = self.get(UVec2::new(texel.x + 1, texel.y));
        let down = self.get(UVec2::new(texel.x, texel.y.saturating_sub(1)));
        let up = self.get(UVec2::new(texel.x, texel.y + 1));
        ((right - left) + (up - down)) * 0.5
    }

    pub fn normal_at(&self, texel: UVec2) -> Vec3 {
        normal_from_gradient(self.gradient(texel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prepass_scales_the_viewport_and_never_collapses() {
        assert_eq!(prepass_size(UVec2::new(1920, 1080), 1.0), UVec2::new(1920, 1080));
        assert_eq!(prepass_size(UVec2::new(1920, 1080), 0.5), UVec2::new(960, 540));
        assert_eq!(prepass_size(UVec2::new(1920, 1080), 0.0), UVec2::new(1, 1));
    }

    #[test]
    fn the_wider_fov_contains_the_displacement() {
        let wide = wider_tan_half(0.5, 1000, 50.0);
        assert!((wide - 0.55).abs() < 1.0e-6);
        let uv = remap_ndc(Vec2::new(1.0, 0.0), 0.5, wide);
        assert!((uv.x - (0.5 + 0.5 * 0.5 / 0.55)).abs() < 1.0e-6);
        assert!((uv.y - 0.5).abs() < 1.0e-6);
        let identity = remap_ndc(Vec2::new(-1.0, 1.0), 0.5, 0.5);
        assert_eq!(identity, Vec2::new(0.0, 1.0));
    }

    #[test]
    fn unprojection_follows_the_camera_basis() {
        let pos = unproject(
            Vec2::ZERO,
            5.0,
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec2::splat(1.0),
        );
        assert_eq!(pos, Vec3::new(1.0, 2.0, 8.0));
        let corner = unproject(
            Vec2::new(1.0, -1.0),
            2.0,
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec2::splat(0.5),
        );
        assert_eq!(corner, Vec3::new(1.0, -1.0, 2.0));
    }

    #[test]
    fn displacement_particles_accumulate_additively() {
        let mut field = DisplacementField::new(UVec2::new(8, 8));
        field.add(UVec2::new(2, 2), Vec2::new(0.1, 0.2));
        field.add(UVec2::new(2, 2), Vec2::new(0.05, -0.1));
        field.add(UVec2::new(9, 9), Vec2::new(1.0, 1.0));
        let stored = field.get(UVec2::new(2, 2));
        assert!((stored.x - 0.15).abs() < 1.0e-6 && (stored.y - 0.1).abs() < 1.0e-6);
        assert_eq!(field.get(UVec2::new(9, 9)), Vec2::ZERO);
        field.clear();
        assert_eq!(field.get(UVec2::new(2, 2)), Vec2::ZERO);
    }

    #[test]
    fn a_flat_displacement_field_is_up() {
        assert_eq!(normal_from_gradient(Vec2::ZERO), Vec3::Y);
        let tilted = normal_from_gradient(Vec2::new(1.0, 0.0));
        assert!(tilted.x < 0.0 && tilted.y > 0.0);
        let field = DisplacementField::new(UVec2::new(4, 4));
        assert_eq!(field.normal_at(UVec2::new(2, 2)), Vec3::Y);
    }

    #[test]
    fn the_finite_far_depth_linearises_both_ways() {
        let (near, far) = (0.1f32, 1000.0);
        assert!(
            ((depth_to_view_depth(0.0, near, far) - far) / far).abs() < 1.0e-3,
            "reverse-Z ndc 0 is the far plane: {}",
            depth_to_view_depth(0.0, near, far)
        );
        assert!(
            (depth_to_view_depth(1.0, near, far) - near).abs() < 1.0e-5,
            "reverse-Z ndc 1 is the near plane: {}",
            depth_to_view_depth(1.0, near, far)
        );
        let mid = depth_to_view_depth(0.5, near, far);
        assert!(mid > near && mid < far, "mid depth sits inside: {mid}");
        let near_foot = pixel_footprint(near, 0.5, 1.5, UVec2::new(1000, 1000));
        let far_foot = pixel_footprint(mid, 0.5, 1.5, UVec2::new(1000, 1000));
        assert!(
            far_foot.x > near_foot.x,
            "the footprint grows with distance"
        );
        assert!((far_foot.x - far_foot.y * 1.5).abs() < 1.0e-6);
    }

    #[test]
    fn the_shader_mirrors_the_prepass_math() {
        let shader = include_str!("../shaders/water/water_prepass.wesl");
        assert!(shader.contains("f32(h & 0xFFFFu) / 32768.0 - 1.0"));
        assert!(shader.contains("amplitude * wp_value_noise(advected * frequency)"));
        assert!(shader.contains("ndc * (wp.main_tan / wp.wide_tan) * 0.5 + vec2<f32>(0.5, 0.5)"));
        assert!(shader.contains("let d = wp.near * wp.far / (wp.near + ndc_depth * (wp.far - wp.near));"));
        assert!(shader.contains("wp_flow_texel(world.xz)"));
        assert!(shader.contains("h_here * wp.fbm_gain + textureLoad(wp_particles, cell, 0).x"));
        assert!(shader.contains("(east - west) / (2.0 * dx)"));
        assert!(shader.contains("(north - south) / (2.0 * dy)"));
        assert!(shader.contains("normalize(vec3(-gx, 1.0, -gz))"));
    }

    #[test]
    fn the_fbm_is_bounded_and_advects_with_the_flow() {
        let mut peak = 0.0f32;
        for i in 0..64 {
            for j in 0..64 {
                let value = fbm_displacement(Vec2::new(i as f32 * 0.3, j as f32 * 0.3), Vec2::ZERO, 0.0);
                assert!(value.is_finite());
                peak = peak.max(value.abs());
            }
        }
        assert!(peak <= 1.0, "four octaves of unit-range noise stay bounded: {peak}");
        let advected = fbm_displacement(Vec2::new(3.0, 4.0), Vec2::new(2.0, 1.0), 3.0);
        let shifted = fbm_displacement(Vec2::new(9.0, 7.0), Vec2::ZERO, 0.0);
        assert!((advected - shifted).abs() < 1.0e-6);
    }
}
