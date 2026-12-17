use bevy::prelude::*;

pub const CAPTURE_TILE: usize = 128;

pub trait HeightSource {
    fn water_at(&self, world: Vec2) -> f32;
    fn surfaces_at(&self, world: Vec2) -> Vec<f32>;
}

#[derive(Clone, Debug)]
pub struct HeightCapture {
    pub origin: Vec2,
    pub texel: f32,
    pub width: usize,
    pub height: usize,
    pub water: Vec<f32>,
    pub ground: Vec<f32>,
    pub valid: Vec<bool>,
    static_water: Vec<f32>,
    static_ground: Vec<f32>,
    static_valid: Vec<bool>,
    static_captured: bool,
}

impl HeightCapture {
    pub fn new(origin: Vec2, texel: f32, width: usize, height: usize) -> Self {
        let cells = width * height;
        Self {
            origin,
            texel,
            width,
            height,
            water: vec![0.0; cells],
            ground: vec![0.0; cells],
            valid: vec![false; cells],
            static_water: vec![0.0; cells],
            static_ground: vec![0.0; cells],
            static_valid: vec![false; cells],
            static_captured: false,
        }
    }

    pub fn world_at(&self, x: usize, y: usize) -> Vec2 {
        self.origin + vec2(x as f32 + 0.5, y as f32 + 0.5) * self.texel
    }

    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    fn sample(&self, source: &dyn HeightSource, x: usize, y: usize) -> (f32, f32, bool) {
        let world = self.world_at(x, y);
        let water = source.water_at(world);
        let mut ground: Option<f32> = None;
        for surface in source.surfaces_at(world) {
            if surface <= water {
                ground = Some(ground.map_or(surface, |g| g.max(surface)));
            }
        }
        match ground {
            Some(ground) => (water, ground, true),
            None => (0.0, 0.0, false),
        }
    }

    pub fn capture_static(&mut self, source: &dyn HeightSource) {
        if self.static_captured {
            return;
        }
        for y in 0..self.height {
            for x in 0..self.width {
                let cell = self.index(x, y);
                let (water, ground, valid) = self.sample(source, x, y);
                self.static_water[cell] = water;
                self.static_ground[cell] = ground;
                self.static_valid[cell] = valid;
            }
        }
        self.static_captured = true;
    }

    pub fn invalidate_static(&mut self) {
        self.static_captured = false;
    }

    pub fn capture_movable(&mut self, source: &dyn HeightSource) {
        for y in 0..self.height {
            for x in 0..self.width {
                let cell = self.index(x, y);
                let (water, ground, valid) = self.sample(source, x, y);
                if valid {
                    self.water[cell] = water;
                    self.ground[cell] = ground;
                    self.valid[cell] = true;
                } else {
                    self.water[cell] = self.static_water[cell];
                    self.ground[cell] = self.static_ground[cell];
                    self.valid[cell] = self.static_valid[cell];
                }
            }
        }
    }

    pub fn staging_tiles(&self) -> Vec<(usize, usize)> {
        let mut tiles = Vec::new();
        let tiles_x = self.width.div_ceil(CAPTURE_TILE);
        let tiles_y = self.height.div_ceil(CAPTURE_TILE);
        for tile_y in 0..tiles_y {
            for tile_x in 0..tiles_x {
                let x0 = tile_x * CAPTURE_TILE;
                let y0 = tile_y * CAPTURE_TILE;
                let x1 = (x0 + CAPTURE_TILE).min(self.width);
                let y1 = (y0 + CAPTURE_TILE).min(self.height);
                let any = (y0..y1).any(|y| (x0..x1).any(|x| self.valid[self.index(x, y)]));
                if any {
                    tiles.push((tile_x, tile_y));
                }
            }
        }
        tiles
    }

    pub fn blend_border(&mut self, baked: &[f32], band: usize) {
        if band == 0 {
            return;
        }
        for y in 0..self.height {
            for x in 0..self.width {
                let cell = self.index(x, y);
                if !self.valid[cell] {
                    continue;
                }
                let edge = x.min(y).min(self.width - 1 - x).min(self.height - 1 - y);
                if edge >= band {
                    continue;
                }
                let weight = 1.0 - edge as f32 / band as f32;
                self.water[cell] = self.water[cell] * (1.0 - weight) + baked[cell] * weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PlaneSource {
        water: f32,
        surfaces: Vec<f32>,
    }

    impl HeightSource for PlaneSource {
        fn water_at(&self, _world: Vec2) -> f32 {
            self.water
        }

        fn surfaces_at(&self, _world: Vec2) -> Vec<f32> {
            self.surfaces.clone()
        }
    }

    struct SlabSource {
        water: f32,
        riverbed: f32,
        slab: Vec3,
        slab_top: f32,
    }

    impl HeightSource for SlabSource {
        fn water_at(&self, _world: Vec2) -> f32 {
            self.water
        }

        fn surfaces_at(&self, world: Vec2) -> Vec<f32> {
            let mut surfaces = vec![self.riverbed];
            let half = self.slab.y * 0.5;
            if world.x > self.slab.x - half
                && world.x < self.slab.x + half
                && world.y > self.slab.z - half
                && world.y < self.slab.z + half
            {
                surfaces.push(self.slab_top);
            }
            surfaces
        }
    }

    #[test]
    fn a_bridge_deck_above_water_is_clipped_out() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 8, 8);
        let source = PlaneSource {
            water: 1.0,
            surfaces: vec![0.0, 2.0],
        };
        capture.capture_movable(&source);
        let cell = capture.index(4, 4);
        assert!(
            capture.valid[cell],
            "water under the deck is still captured"
        );
        assert_eq!(
            capture.ground[cell], 0.0,
            "the deck is clipped, the riverbed remains"
        );
        assert_eq!(capture.water[cell], 1.0);
    }

    #[test]
    fn a_dry_pixel_is_invalid() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 4, 4);
        let source = PlaneSource {
            water: -1.0,
            surfaces: vec![0.0],
        };
        capture.capture_movable(&source);
        assert!(capture.valid.iter().all(|v| !*v));
    }

    #[test]
    fn the_static_layer_captures_once_until_invalidated() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 4, 4);
        capture.capture_static(&PlaneSource {
            water: 1.0,
            surfaces: vec![0.0],
        });
        capture.capture_static(&PlaneSource {
            water: 5.0,
            surfaces: vec![4.0],
        });
        capture.capture_movable(&PlaneSource {
            water: -1.0,
            surfaces: vec![],
        });
        let cell = capture.index(2, 2);
        assert_eq!(
            capture.water[cell], 1.0,
            "the second static capture was a no-op"
        );
        assert!(
            capture.valid[cell],
            "dry movable texels fall back to the static layer"
        );
        capture.invalidate_static();
        capture.capture_static(&PlaneSource {
            water: 5.0,
            surfaces: vec![4.0],
        });
        capture.capture_movable(&PlaneSource {
            water: -1.0,
            surfaces: vec![],
        });
        assert_eq!(capture.water[cell], 5.0, "invalidation forces a recapture");
    }

    #[test]
    fn movable_geometry_composites_over_the_static_layer() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 8, 8);
        let static_source = PlaneSource {
            water: 1.0,
            surfaces: vec![0.0],
        };
        capture.capture_static(&static_source);
        let boat = SlabSource {
            water: 1.0,
            riverbed: 0.0,
            slab: vec3(4.0, 2.0, 4.0),
            slab_top: 0.5,
        };
        capture.capture_movable(&boat);
        assert_eq!(
            capture.ground[capture.index(4, 4)],
            0.5,
            "the hull under water is captured"
        );
        assert_eq!(
            capture.ground[capture.index(1, 1)],
            0.0,
            "away from the boat the riverbed stands"
        );
    }

    #[test]
    fn staging_skips_empty_tiles() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 2 * CAPTURE_TILE, 2 * CAPTURE_TILE);
        let source = PlaneSource {
            water: 1.0,
            surfaces: vec![0.0],
        };
        capture.capture_movable(&source);
        assert_eq!(capture.staging_tiles().len(), 4);
        let dry = HeightCapture::new(Vec2::ZERO, 1.0, 2 * CAPTURE_TILE, 2 * CAPTURE_TILE);
        assert!(dry.staging_tiles().is_empty());
    }

    #[test]
    fn the_border_band_blends_toward_baked_water() {
        let mut capture = HeightCapture::new(Vec2::ZERO, 1.0, 16, 16);
        capture.capture_movable(&PlaneSource {
            water: 1.0,
            surfaces: vec![0.0],
        });
        let baked = vec![0.0; 16 * 16];
        capture.blend_border(&baked, 4);
        let edge = capture.water[capture.index(0, 8)];
        let mid = capture.water[capture.index(1, 8)];
        assert!(edge < 0.3, "the edge approaches the baked value: {edge}");
        assert!(mid > edge && mid < 1.0, "the band ramps: {mid}");
        assert_eq!(
            capture.water[capture.index(8, 8)],
            1.0,
            "the interior is untouched"
        );
    }
}
