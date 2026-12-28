use std::sync::Arc;

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy_shader_kit::{WorldField, WorldGridSpec};
use half::f16;

use crate::ocean::SeaState;
use crate::render::{WaterMaterial, WaterSurface};
use crate::simulation::ripples::RippleField;
use crate::simulation::surface_waves::SurfaceWaveField;

pub const OBSTACLE_WAKE_REACH: f32 = 3.0;
pub const OBSTACLE_CROWN_BAND: f32 = OBSTACLE_WAKE_REACH;
pub const OBSTACLE_FOAM_BAND: f32 = 0.7;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ObstacleShape {
    Ellipsoid { radii: Vec3 },
    Capsule { ends: [Vec2; 2], radius: f32 },
    MultiSphere { spheres: [Vec2; 4], radii: [f32; 4], count: u32 },
}

impl Default for ObstacleShape {
    fn default() -> Self {
        Self::Ellipsoid {
            radii: Vec3::splat(1.0),
        }
    }
}

#[derive(Component, Clone, Copy, Debug, Default)]
pub struct WaterObstacle {
    pub radius: f32,
    pub half_height: f32,
    pub shape: ObstacleShape,
}

#[derive(Clone, Copy, Debug)]
pub struct PlacedObstacle {
    pub center: Vec3,
    pub obstacle: WaterObstacle,
    pub in_ocean: bool,
}

impl PlacedObstacle {
    pub fn new(center: Vec3, radius: f32, half_height: f32) -> Self {
        Self {
            center,
            obstacle: WaterObstacle {
                radius,
                half_height,
                shape: ObstacleShape::Ellipsoid {
                    radii: Vec3::new(radius, half_height, radius),
                },
            },
            in_ocean: true,
        }
    }

    pub fn footprint(&self, at: Vec2) -> ObstacleSample {
        obstacle_footprint(self.center, &self.obstacle, at)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ObstacleSample {
    pub distance: f32,
    pub grad: Vec2,
    pub crown: f32,
}

fn planar(center: Vec3) -> Vec2 {
    vec2(center.x, center.z)
}

fn segment_closest(start: Vec2, end: Vec2, at: Vec2) -> Vec2 {
    let span = end - start;
    let t = (at - start).dot(span) / span.length_squared().max(1.0e-6);
    start + span * t.clamp(0.0, 1.0)
}

pub fn obstacle_footprint(center: Vec3, obstacle: &WaterObstacle, at: Vec2) -> ObstacleSample {
    let offset = at - planar(center);
    let (distance, grad, crown) = match obstacle.shape {
        ObstacleShape::Ellipsoid { radii } => {
            let flat = vec2(radii.x.max(0.01), radii.z.max(0.01));
            let scaled = offset / flat;
            let radial = scaled.length();
            let normal = vec2(offset.x / (flat.x * flat.x), offset.y / (flat.y * flat.y));
            let grad = normal.try_normalize().unwrap_or(Vec2::X);
            let dome = (1.0 - radial * radial).max(0.0).sqrt();
            (
                (radial - 1.0) * flat.min_element(),
                grad,
                center.y + radii.y.max(obstacle.half_height) * dome,
            )
        }
        ObstacleShape::Capsule { ends, radius } => {
            let start = planar(center) + ends[0];
            let end = planar(center) + ends[1];
            let closest = segment_closest(start, end, at);
            let outward = at - closest;
            let radial = outward.length();
            let grad = if radial > 1.0e-5 {
                outward / radial
            } else {
                Vec2::X
            };
            let dome = (1.0 - (radial / radius.max(0.01)).powi(2)).max(0.0).sqrt();
            (
                radial - radius,
                grad,
                center.y + obstacle.half_height * dome,
            )
        }
        ObstacleShape::MultiSphere {
            spheres,
            radii,
            count,
        } => {
            let mut best = f32::MAX;
            let mut grad = Vec2::X;
            let mut crown = center.y;
            for i in 0..count.min(4) as usize {
                let radius = radii[i].max(0.01);
                let outward = at - (planar(center) + spheres[i]);
                let radial = outward.length();
                let distance = radial - radius;
                if distance < best {
                    best = distance;
                    grad = if radial > 1.0e-5 {
                        outward / radial
                    } else {
                        Vec2::X
                    };
                }
                let dome = (1.0 - (radial / radius).powi(2)).max(0.0).sqrt();
                crown = crown.max(center.y + obstacle.half_height * dome);
            }
            (best, grad, crown)
        }
    };
    ObstacleSample { distance, grad, crown }
}

#[derive(Clone, Debug)]
pub struct ObstacleGrid {
    pub spec: WorldGridSpec,
    pub obstacles: Vec<PlacedObstacle>,
    pub data: Vec<[f32; 4]>,
}

impl ObstacleGrid {
    pub fn sample_at(&self, world: Vec2) -> ObstacleSample {
        let pos = (world - self.spec.bounds_min) / self.spec.cell;
        if !pos.cmpge(Vec2::ZERO).all() || !pos.cmplt(self.spec.resolution.as_vec2()).all() {
            return ObstacleSample {
                distance: f32::MAX,
                grad: Vec2::X,
                crown: 0.0,
            };
        }
        let column = pos.x as usize;
        let row = pos.y as usize;
        let texel = self.data[row * self.spec.resolution.x as usize + column];
        ObstacleSample {
            distance: texel[0],
            grad: vec2(texel[1], texel[2]),
            crown: texel[3],
        }
    }

    pub fn map_image(&self) -> Image {
        let mut data = Vec::with_capacity(self.data.len() * 8);
        for texel in &self.data {
            for value in texel {
                data.extend(f16::from_f32(*value).to_le_bytes());
            }
        }
        let resolution = self.spec.resolution;
        let mut image = Image::new(
            Extent3d {
                width: resolution.x,
                height: resolution.y,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        image.sampler = crate::simulation::terrain_sampler();
        image
    }
}

#[derive(Clone, Debug, Resource)]
pub struct ObstacleField(pub Arc<ObstacleGrid>);

impl ObstacleField {
    pub fn sample_at(&self, world: Vec2) -> ObstacleSample {
        self.0.sample_at(world)
    }

    pub fn map_image(&self) -> Image {
        self.0.map_image()
    }

    pub fn world_field(&self) -> WorldField {
        WorldField {
            bounds_min: self.0.spec.bounds_min,
            inv_size: self.0.spec.inv_size,
        }
    }
}

pub fn obstacle_bounds(obstacles: &[PlacedObstacle], margin: f32) -> (Vec2, Vec2) {
    let mut low = Vec2::splat(f32::MAX);
    let mut high = Vec2::splat(f32::MIN);
    for placed in obstacles {
        let reach = placed.obstacle.radius + margin;
        let center = match placed.obstacle.shape {
            ObstacleShape::Capsule { ends, radius } => {
                low = low.min(planar(placed.center) + ends[0] - Vec2::splat(radius));
                low = low.min(planar(placed.center) + ends[1] - Vec2::splat(radius));
                high = high.max(planar(placed.center) + ends[0] + Vec2::splat(radius));
                high = high.max(planar(placed.center) + ends[1] + Vec2::splat(radius));
                planar(placed.center)
            }
            _ => planar(placed.center),
        };
        low = low.min(center - Vec2::splat(reach));
        high = high.max(center + Vec2::splat(reach));
    }
    if low.x > high.x {
        return (Vec2::splat(-1.0), Vec2::splat(1.0));
    }
    (low - Vec2::splat(margin), high + Vec2::splat(margin))
}

fn obstacle_top(placed: &PlacedObstacle) -> f32 {
    placed.center.y
        + match placed.obstacle.shape {
            ObstacleShape::Ellipsoid { radii } => radii.y.max(placed.obstacle.half_height),
            _ => placed.obstacle.half_height,
        }
}

pub fn bake_obstacle_field(obstacles: &[PlacedObstacle], spec: WorldGridSpec) -> ObstacleField {
    let count = (spec.resolution.x * spec.resolution.y) as usize;
    let mut data = vec![[f32::MAX, 0.0, 0.0, 0.0]; count];
    for row in 0..spec.resolution.y {
        for column in 0..spec.resolution.x {
            let at = spec.bounds_min
                + (Vec2::new(column as f32, row as f32) + Vec2::splat(0.5)) * spec.cell;
            let mut best = ObstacleSample {
                distance: f32::MAX,
                grad: Vec2::X,
                crown: 0.0,
            };
            let mut top = 0.0;
            for placed in obstacles {
                let sample = placed.footprint(at);
                if sample.distance < best.distance {
                    best = sample;
                    top = obstacle_top(placed);
                }
            }
            let crown = if best.distance < OBSTACLE_CROWN_BAND {
                top
            } else {
                0.0
            };
            data[(row * spec.resolution.x + column) as usize] =
                [best.distance, best.grad.x, best.grad.y, crown];
        }
    }
    ObstacleField(Arc::new(ObstacleGrid {
        spec,
        obstacles: obstacles.to_vec(),
        data,
    }))
}

pub fn obstacle_spec(obstacles: &[PlacedObstacle], cell: f32) -> WorldGridSpec {
    let (low, high) = obstacle_bounds(obstacles, 4.0);
    let size = (high - low).max(Vec2::splat(cell));
    let resolution = (size / cell).ceil().max(Vec2::splat(2.0)).min(Vec2::splat(1024.0));
    WorldGridSpec::new(
        UVec2::new(resolution.x as u32, resolution.y as u32),
        low,
        resolution * Vec2::splat(cell),
    )
}

#[derive(Resource, Default)]
pub struct ObstacleMap(pub Option<(u64, Handle<Image>)>);

pub fn sync_obstacle_materials(
    surface: Option<Res<WaterSurface>>,
    field: Option<Res<ObstacleField>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut map_state: ResMut<ObstacleMap>,
) {
    let (Some(surface), Some(field)) = (surface, field) else {
        return;
    };
    let stamp = Arc::as_ptr(&field.0) as u64;
    let fresh = match map_state.0.as_ref() {
        Some((last, _)) => *last != stamp,
        None => true,
    };
    if !fresh {
        return;
    }
    let map = match map_state.0.as_ref() {
        Some((_, handle)) if images.contains(handle) => handle.clone(),
        _ => images.add(field.map_image()),
    };
    let world = field.world_field();
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        material.extension.obstacle_field = world;
        material.extension.obstacle_map = map.clone();
        material.extension.rocks = true;
    }
    map_state.0 = Some((stamp, map));
}

pub fn stamp_obstacle_boundaries(
    field: &mut SurfaceWaveField,
    obstacles: &[PlacedObstacle],
    texel: f32,
) {
    for placed in obstacles {
        let reach = placed.obstacle.radius + texel;
        let low = (planar(placed.center) - Vec2::splat(reach)) / texel;
        let high = (planar(placed.center) + Vec2::splat(reach)) / texel;
        for cell_y in low.y.floor() as i32..=high.y.ceil() as i32 {
            for cell_x in low.x.floor() as i32..=high.x.ceil() as i32 {
                if cell_x < 0 || cell_y < 0 {
                    continue;
                }
                let (x, y) = (cell_x as usize, cell_y as usize);
                if x >= field.size || y >= field.size {
                    continue;
                }
                let world = vec2(cell_x as f32, cell_y as f32) * texel + Vec2::splat(0.5 * texel);
                if placed.footprint(world).distance <= 0.0 {
                    field.set_boundary(x, y, true);
                }
            }
        }
    }
}

pub const ROCK_SPLASH_REACH: f32 = 0.5;
pub const ROCK_SPLASH_PERIOD: f32 = 1.7;
pub const ROCK_SPLASH_LIFE: f32 = 0.9;
pub const ROCK_SPLASH_PERIOD_SPREAD: f32 = 0.4;
const ROCK_SPLASH_WASH_ENERGY: f32 = 0.6;

fn splash_stagger(index: usize, now: f32) -> f32 {
    ((index as f32 * 0.6180339887 + now * 1.7341575).fract() - 0.5) * 2.0
}

fn splash_washes(crown: f32, surface: f32) -> bool {
    surface <= crown + ROCK_SPLASH_REACH
}

fn splash_strength(crown: f32, surface: f32) -> f32 {
    (surface - crown + ROCK_SPLASH_REACH * 3.0).clamp(0.1, 2.0)
}

#[derive(Resource, Default)]
pub struct RockSplashes {
    pub points: Vec<(Vec3, f32)>,
    cooldowns: Vec<f32>,
}

pub fn splash_rocks(
    time: Res<Time>,
    sea: Res<SeaState>,
    field: Option<Res<ObstacleField>>,
    mut ripples: ResMut<RippleField>,
    mut splashes: ResMut<RockSplashes>,
) {
    let Some(field) = field else {
        return;
    };
    let now = time.elapsed_secs();
    splashes.points.retain(|(_, until)| *until > now);
    splashes.cooldowns.resize(field.0.obstacles.len(), 0.0);
    if sea.effective_wave_energy() < ROCK_SPLASH_WASH_ENERGY {
        return;
    }
    for (index, placed) in field.0.obstacles.iter().enumerate() {
        if now < splashes.cooldowns[index] || !placed.in_ocean {
            continue;
        }
        let crown = placed.center.y + placed.obstacle.half_height;
        let swell = sea
            .fft_wave_height_at(placed.center.x, placed.center.z, now)
            .unwrap_or(0.0);
        let surface = swell + sea.effective_swash_amplitude() + sea.sea_level;
        if !splash_washes(crown, surface) {
            continue;
        }
        let stagger = 1.0 + ROCK_SPLASH_PERIOD_SPREAD * splash_stagger(index, now);
        splashes.cooldowns[index] = now + ROCK_SPLASH_PERIOD * stagger;
        let strength = splash_strength(crown, surface);
        ripples.splash(placed.center, strength * 0.5, placed.obstacle.radius * 1.5);
        splashes.points.push((
            placed.center + Vec3::Y * placed.obstacle.half_height,
            now + ROCK_SPLASH_LIFE,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> WorldGridSpec {
        WorldGridSpec::new(UVec2::splat(64), Vec2::splat(-32.0), Vec2::splat(64.0))
    }

    #[test]
    fn an_ellipsoid_bakes_a_signed_footprint_with_a_crown() {
        let rock = PlacedObstacle::new(vec3(0.0, 1.0, 0.0), 2.0, 1.5);
        let field = bake_obstacle_field(&[rock], spec());
        let inside = field.sample_at(Vec2::ZERO);
        let outside = field.sample_at(vec2(8.0, 0.0));
        assert!(inside.distance < 0.0, "the rock interior reads negative");
        assert!(outside.distance > 4.0, "open water reads far from the rock");
        assert!(
            (inside.crown - 2.5).abs() < 0.1,
            "the crown carries the rock top: {}",
            inside.crown
        );
        let outward = vec2(0.5, 0.5).normalize();
        assert!(
            inside.grad.dot(outward) > 0.9,
            "the gradient points off the rock face: {:?}",
            inside.grad
        );
    }

    #[test]
    fn the_crown_is_baked_where_the_foam_reads_it() {
        let rock = PlacedObstacle::new(vec3(0.0, 1.0, 0.0), 2.0, 1.5);
        let field = bake_obstacle_field(&[rock], spec());
        let flank = field.sample_at(vec2(4.8, 0.0));
        assert!(
            flank.distance > OBSTACLE_FOAM_BAND && flank.distance < OBSTACLE_WAKE_REACH,
            "the probe sits in the wake band, off the rock face: {}",
            flank.distance
        );
        assert!(
            (flank.crown - 2.5).abs() < 0.01,
            "the wake band must carry the rock top, not the empty fill: {}",
            flank.crown
        );
    }

    #[test]
    fn a_capsule_bakes_its_segment_footprint() {
        let mut rock = PlacedObstacle::new(Vec3::ZERO, 1.0, 1.0);
        rock.obstacle.shape = ObstacleShape::Capsule {
            ends: [vec2(-3.0, 0.0), vec2(3.0, 0.0)],
            radius: 1.0,
        };
        let field = bake_obstacle_field(&[rock], spec());
        assert!(field.sample_at(vec2(0.0, 0.0)).distance < 0.0);
        assert!(field.sample_at(vec2(0.0, 4.0)).distance > 2.5);
    }

    #[test]
    fn the_map_image_round_trips_the_obstacle_channels() {
        let rock = PlacedObstacle::new(vec3(0.0, 1.0, 0.0), 2.0, 1.5);
        let field = bake_obstacle_field(&[rock], spec());
        let image = field.map_image();
        let bytes = image.data.as_ref().expect("the map carries pixels");
        assert_eq!(bytes.len(), 64 * 64 * 8);
        let slot = (32 * 64 + 32) * 8;
        let distance = f16::from_le_bytes([bytes[slot], bytes[slot + 1]]).to_f32();
        assert!(distance < 0.0, "the interior distance survives f16: {distance}");
    }

    #[test]
    fn a_rock_footprint_blocks_the_wave_grid() {
        let mut grid = SurfaceWaveField::new(
            32,
            crate::simulation::surface_waves::SurfaceWaveParams::default(),
        );
        let rock = PlacedObstacle::new(vec3(8.0, 0.0, 8.0), 2.0, 1.0);
        stamp_obstacle_boundaries(&mut grid, &[rock], 0.5);
        assert!(grid.boundary_at(16, 16), "the rock centre blocks its cell");
        assert!(!grid.boundary_at(2, 2), "open water stays free");
    }

    #[test]
    fn the_bake_bounds_wrap_every_footprint() {
        let rocks = [
            PlacedObstacle::new(vec3(10.0, 0.0, 0.0), 2.0, 1.0),
            PlacedObstacle::new(vec3(-10.0, 0.0, 5.0), 3.0, 1.0),
        ];
        let (low, high) = obstacle_bounds(&rocks, 4.0);
        assert!(low.x < -17.0 && high.x > 16.0);
    }

    #[test]
    fn a_submerged_rock_never_splashes() {
        assert!(
            !splash_washes(-1.5, 0.5),
            "a boulder under the sea must not ring on empty water"
        );
        assert!(splash_washes(0.0, 0.4), "a rock at the waterline washes");
    }

    #[test]
    fn a_rock_always_above_the_sea_still_splashes() {
        assert!(splash_washes(3.0, 0.5), "waves still break on a dry stack");
    }

    #[test]
    fn splash_strength_peaks_where_the_sea_reaches_the_crown() {
        let washing = splash_strength(0.0, 0.4);
        let dry = splash_strength(3.0, 0.5);
        assert!(
            washing > dry,
            "a washed crown throws more spray than a dry one: {washing} vs {dry}"
        );
        assert!(dry > 0.0);
    }

    fn splash_app(sea: SeaState) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_millis(20),
            ))
            .insert_resource(sea)
            .init_resource::<RippleField>()
            .init_resource::<RockSplashes>()
            .add_systems(Update, splash_rocks);
        let rock = PlacedObstacle::new(vec3(0.0, 0.2, 0.0), 1.5, 0.8);
        let field = bake_obstacle_field(&[rock], obstacle_spec(&[rock], 0.5));
        app.insert_resource(field);
        app
    }

    #[test]
    fn calm_water_never_rings_a_waterline_boulder() {
        let mut app = splash_app(SeaState::default());
        for _ in 0..40 {
            app.update();
        }
        assert!(
            app.world().resource::<RippleField>().waves.is_empty(),
            "a calm sea laps its boulders instead of ringing them"
        );
    }

    #[test]
    fn a_storm_rings_the_boulders_the_sea_washes() {
        let mut app = splash_app(SeaState {
            wave_energy: 1.0,
            sea_level: 0.4,
            ..SeaState::default()
        });
        for _ in 0..40 {
            app.update();
        }
        assert!(
            !app.world().resource::<RippleField>().waves.is_empty(),
            "a washing storm must still throw splash rings"
        );
    }

    #[test]
    fn the_splash_stagger_stays_inside_its_band() {
        for index in 0..64 {
            let stagger = splash_stagger(index, 12.5);
            assert!((-1.0..=1.0).contains(&stagger), "{stagger}");
        }
    }
}
