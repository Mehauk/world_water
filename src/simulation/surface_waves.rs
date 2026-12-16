use bevy::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceWaveParams {
    pub alpha: f32,
    pub beta: f32,
    pub damping: f32,
}

impl Default for SurfaceWaveParams {
    fn default() -> Self {
        Self {
            alpha: 0.25,
            beta: 0.98,
            damping: 0.995,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceWaveDomain {
    Local,
    Toroidal,
}

#[derive(Clone, Debug)]
pub struct SurfaceWaveField {
    pub size: usize,
    pub params: SurfaceWaveParams,
    pub domain: SurfaceWaveDomain,
    pub offset: IVec2,
    prev: Vec<f32>,
    older: Vec<f32>,
    boundary: Vec<bool>,
}

impl SurfaceWaveField {
    pub fn new(size: usize, params: SurfaceWaveParams) -> Self {
        Self {
            size,
            params,
            domain: SurfaceWaveDomain::Local,
            offset: IVec2::ZERO,
            prev: vec![0.0; size * size],
            older: vec![0.0; size * size],
            boundary: vec![false; size * size],
        }
    }

    pub fn height(&self) -> &[f32] {
        &self.prev
    }

    pub fn set_boundary(&mut self, x: usize, y: usize, blocked: bool) {
        self.boundary[y * self.size + x] = blocked;
    }

    pub fn boundary_at(&self, x: usize, y: usize) -> bool {
        self.boundary[y * self.size + x]
    }

    pub fn stamp(&mut self, x: usize, y: usize, amount: f32) {
        if x < self.size && y < self.size && !self.boundary_at(x, y) {
            self.prev[y * self.size + x] += amount;
        }
    }

    fn neighbour(&self, x: i32, y: i32, here: usize) -> f32 {
        let (sx, sy) = match self.domain {
            SurfaceWaveDomain::Local => {
                if x < 0 || y < 0 || x >= self.size as i32 || y >= self.size as i32 {
                    return self.prev[here];
                }
                (x as usize, y as usize)
            }
            SurfaceWaveDomain::Toroidal => (
                x.rem_euclid(self.size as i32) as usize,
                y.rem_euclid(self.size as i32) as usize,
            ),
        };
        let cell = sy * self.size + sx;
        if self.boundary[cell] {
            return self.prev[here];
        }
        self.prev[cell]
    }

    pub fn step(&mut self) {
        let alpha = self.params.alpha;
        let beta = self.params.beta;
        let damping = self.params.damping;
        let mut next = vec![0.0f32; self.size * self.size];
        for y in 0..self.size {
            for x in 0..self.size {
                let here = y * self.size + x;
                if self.boundary[here] {
                    next[here] = 0.0;
                    continue;
                }
                let x = x as i32;
                let y = y as i32;
                let sum = self.neighbour(x + 1, y, here)
                    + self.neighbour(x - 1, y, here)
                    + self.neighbour(x, y + 1, here)
                    + self.neighbour(x, y - 1, here);
                let held = self.prev[here];
                next[here] = damping
                    * (held + beta * (held - self.older[here]) + alpha * (sum - 4.0 * held));
            }
        }
        self.older = std::mem::take(&mut self.prev);
        self.prev = next;
    }

    pub fn set_offset(&mut self, offset: IVec2) {
        let advance = offset - self.offset;
        self.offset = offset;
        if self.domain != SurfaceWaveDomain::Toroidal {
            return;
        }
        let size = self.size as i32;
        let strips_x = advance.x.abs().min(size);
        let start_x = if advance.x > 0 {
            offset.x - advance.x
        } else {
            offset.x
        };
        for strip in 0..strips_x {
            let column = (start_x + strip).rem_euclid(size) as usize;
            for y in 0..self.size {
                self.prev[y * self.size + column] = 0.0;
                self.older[y * self.size + column] = 0.0;
            }
        }
        let strips_y = advance.y.abs().min(size);
        let start_y = if advance.y > 0 {
            offset.y - advance.y
        } else {
            offset.y
        };
        for strip in 0..strips_y {
            let row = (start_y + strip).rem_euclid(size) as usize;
            for x in 0..self.size {
                self.prev[row * self.size + x] = 0.0;
                self.older[row * self.size + x] = 0.0;
            }
        }
    }

    pub fn world_texel(&self, world: Vec2, texel: f32) -> IVec2 {
        let cell = (world / texel).floor().as_ivec2();
        match self.domain {
            SurfaceWaveDomain::Local => cell,
            SurfaceWaveDomain::Toroidal => IVec2::new(
                cell.x.rem_euclid(self.size as i32),
                cell.y.rem_euclid(self.size as i32),
            ),
        }
    }

    pub fn sample(&self, texel: IVec2) -> f32 {
        let x = texel.x.rem_euclid(self.size as i32) as usize;
        let y = texel.y.rem_euclid(self.size as i32) as usize;
        self.prev[y * self.size + x]
    }

    pub fn normal_at(&self, texel: IVec2, texel_size: f32) -> Vec3 {
        let dhx = self.sample(texel + IVec2::X) - self.sample(texel - IVec2::X);
        let dhy = self.sample(texel + IVec2::Y) - self.sample(texel - IVec2::Y);
        vec3(-dhx, 2.0 * texel_size, -dhy).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamped_pulse_stays_bounded_over_many_steps() {
        let mut field = SurfaceWaveField::new(32, SurfaceWaveParams::default());
        field.stamp(16, 16, 1.0);
        for _ in 0..600 {
            field.step();
        }
        let peak = field.height().iter().fold(0.0f32, |acc, h| acc.max(*h));
        assert!(
            field.height().iter().all(|h| h.is_finite()) && peak <= 1.0,
            "the wave stays bounded: {peak}"
        );
    }

    #[test]
    fn the_normal_of_a_rising_slope_tilts_back() {
        let mut field = SurfaceWaveField::new(16, SurfaceWaveParams::default());
        field.stamp(6, 5, 1.0);
        let steep = field.normal_at(IVec2::new(5, 5), 0.5);
        assert!(
            steep.x < 0.0 && steep.y > 0.0 && steep.z.abs() < 1.0e-6,
            "height rising with +x tilts the normal to -x, up stays +y: {steep}"
        );
        let flat = field.normal_at(IVec2::new(5, 5), 10.0);
        assert!(
            flat.y > steep.y,
            "coarser texels flatten the same height step: {flat} vs {steep}"
        );
    }

    #[test]
    fn waves_reflect_off_a_walled_box() {
        let mut field = SurfaceWaveField::new(16, SurfaceWaveParams::default());
        for i in 0..16 {
            field.set_boundary(0, i, true);
            field.set_boundary(15, i, true);
            field.set_boundary(i, 0, true);
            field.set_boundary(i, 15, true);
        }
        field.stamp(4, 8, 1.0);
        let mut peak: f32 = 0.0;
        for _ in 0..400 {
            field.step();
            peak = peak.max(field.height()[8 * 16 + 12]);
        }
        assert!(
            peak > 0.05,
            "the pulse must reach and reflect from the far wall"
        );
        assert!(field.height().iter().all(|h| h.is_finite()));
    }

    #[test]
    fn a_pulse_diffracts_round_the_end_of_a_wall() {
        let mut field = SurfaceWaveField::new(32, SurfaceWaveParams::default());
        for y in 0..28 {
            field.set_boundary(16, y, true);
        }
        field.stamp(8, 16, 1.0);
        let mut beyond = 0.0f32;
        for _ in 0..300 {
            field.step();
            beyond = beyond.max(field.sample(IVec2::new(24, 16)));
        }
        assert!(
            beyond > 1.0e-3,
            "the ripple diffracts around the wall: {beyond}"
        );
    }

    #[test]
    fn the_toroidal_domain_scrolls_without_wrapping_stale_impulses() {
        let mut field = SurfaceWaveField::new(16, SurfaceWaveParams::default());
        field.domain = SurfaceWaveDomain::Toroidal;
        field.stamp(2, 8, 1.0);
        field.stamp(12, 8, 1.0);
        field.set_offset(IVec2::new(6, 0));
        let mut stale = 0.0f32;
        for column in 0..6 {
            for y in 0..16 {
                stale = stale.max(field.sample(IVec2::new(column, y)).abs());
            }
        }
        assert!(
            stale < 1.0e-6,
            "the strip that wrapped from behind to the front is cleared: {stale}"
        );
        let kept = field.sample(IVec2::new(12, 8));
        assert!(
            kept > 0.5,
            "waves outside the wrapped strip survive: {kept}"
        );
    }

    #[test]
    fn a_negative_advance_clears_only_the_wrapped_strip() {
        let mut field = SurfaceWaveField::new(16, SurfaceWaveParams::default());
        field.domain = SurfaceWaveDomain::Toroidal;
        field.stamp(2, 8, 1.0);
        field.stamp(12, 8, 1.0);
        field.set_offset(IVec2::new(-1, 0));
        assert!(
            field.sample(IVec2::new(15, 8)).abs() < 1.0e-6,
            "the column that wrapped in from the front is cleared"
        );
        assert!(
            field.sample(IVec2::new(2, 8)) > 0.5,
            "a step back must not erase the grid"
        );
        assert!(field.sample(IVec2::new(12, 8)) > 0.5);
        field.set_offset(IVec2::new(-17, 0));
        assert!(
            field.height().iter().all(|h| h.abs() < 1.0e-6),
            "an advance of a full lap clears everything"
        );
    }

    #[test]
    fn the_shader_mirrors_the_wave_update() {
        let shader = include_str!("../shaders/water/surface_wave.wesl");
        assert!(shader.contains(
            "sw_sim.damping * (held + sw_sim.beta * (held - older) + sw_sim.alpha * (sum - 4.0 * held))"
        ));
        assert!(shader.contains("textureLoad(sw_boundary, cell, 0).x > 0.0"));
        assert!(shader.contains("return here_value;"));
        assert!(shader.contains("cell + vec2<i32>(sw_sim.offset_x, sw_sim.offset_y)"));
        assert!(shader.contains("((cell.x % size) + size) % size"));
        assert!(shader.contains("fn surface_wave_clear"));
        assert!(shader.contains("d < strips"));
        assert!(shader.contains("textureStore(sw_older_rw, cell"));
    }

    #[test]
    fn the_toroidal_sample_wraps_around() {
        let mut field = SurfaceWaveField::new(8, SurfaceWaveParams::default());
        field.domain = SurfaceWaveDomain::Toroidal;
        assert_eq!(field.world_texel(vec2(1.0, 1.0), 1.0), IVec2::new(1, 1));
        assert_eq!(field.world_texel(vec2(-1.0, -1.0), 1.0), IVec2::new(7, 7));
    }
}
