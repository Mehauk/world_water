use bevy::prelude::*;
use bevy::render::render_resource::ShaderType;

use super::cdlod::{CdlodPatch, cdlod_select_lod};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadtreeConfig {
    pub world_size: f32,
    pub root_size: f32,
    pub max_level: u32,
    pub lod_base: f32,
    pub node_limit_per_level: usize,
}

impl Default for QuadtreeConfig {
    fn default() -> Self {
        Self {
            world_size: 4096.0,
            root_size: 1024.0,
            max_level: 8,
            lod_base: 16.0,
            node_limit_per_level: 256,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Node {
    level: u32,
    x: i32,
    y: i32,
}

#[derive(Clone, Debug, Default)]
pub struct QuadtreeOutput {
    pub patches: Vec<CdlodPatch>,
    pub overflowed: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType)]
pub struct QuadtreeUniform {
    pub world_size: f32,
    pub root_size: f32,
    pub lod_base: f32,
    pub pad0: f32,
    pub camera: Vec2,
    pub max_level: u32,
    pub node_limit: u32,
    pub roots_per_axis: u32,
    pub pad1: u32,
}

impl QuadtreeUniform {
    pub fn new(config: &QuadtreeConfig, camera: Vec2) -> Self {
        Self {
            world_size: config.world_size,
            root_size: config.root_size,
            lod_base: config.lod_base,
            pad0: 0.0,
            camera,
            max_level: config.max_level,
            node_limit: config.node_limit_per_level as u32,
            roots_per_axis: (config.world_size / config.root_size).max(1.0) as u32,
            pad1: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType)]
pub struct SweDomainUniform {
    pub origin: Vec2,
    pub texel_size: f32,
    pub size: u32,
    pub node_size: f32,
    pub nodes_per_axis: u32,
    pub pad0: u32,
    pub pad1: u32,
}

pub fn quadtree_traverse(config: &QuadtreeConfig, camera: Vec2) -> QuadtreeOutput {
    let mut output = QuadtreeOutput::default();
    let roots_per_axis = (config.world_size / config.root_size).max(1.0) as i32;
    let mut current: Vec<Node> = Vec::new();
    for y in 0..roots_per_axis {
        for x in 0..roots_per_axis {
            current.push(Node { level: 0, x, y });
        }
    }
    let origin = Vec2::splat(-config.world_size * 0.5);

    for _level in 0..=config.max_level {
        let mut next: Vec<Node> = Vec::new();
        let mut emitted_at_level = 0usize;
        for node in &current {
            let size = config.root_size / (1u32 << node.level) as f32;
            let patch = CdlodPatch {
                origin: origin + vec2(node.x as f32 * size, node.y as f32 * size),
                size,
                level: node.level,
            };
            let distance = patch.center().distance(camera);
            let (wanted, _) = cdlod_select_lod(distance, config.lod_base);
            let desired_size = config.lod_base * (1u32 << wanted.min(config.max_level)) as f32;
            if size <= desired_size || node.level == config.max_level {
                emitted_at_level += 1;
                output.patches.push(patch);
            } else {
                for dy in 0..2 {
                    for dx in 0..2 {
                        next.push(Node {
                            level: node.level + 1,
                            x: node.x * 2 + dx,
                            y: node.y * 2 + dy,
                        });
                    }
                }
            }
        }
        if emitted_at_level > config.node_limit_per_level {
            output.overflowed = true;
        }
        current = next;
        if current.is_empty() {
            break;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::mesh::cdlod::CDLOD_GRID_SIZE;

    fn config() -> QuadtreeConfig {
        QuadtreeConfig {
            world_size: 256.0,
            root_size: 64.0,
            max_level: 6,
            lod_base: 8.0,
            node_limit_per_level: 256,
        }
    }

    #[test]
    fn traversal_covers_the_world_exactly_once() {
        let config = config();
        let output = quadtree_traverse(&config, Vec2::ZERO);
        assert!(!output.overflowed);
        let mut holes = 0;
        let mut overlaps = 0;
        let samples = 32;
        let step = config.world_size / samples as f32;
        for sy in 0..samples {
            for sx in 0..samples {
                let point = vec2(
                    -config.world_size * 0.5 + sx as f32 * step + step * 0.5,
                    -config.world_size * 0.5 + sy as f32 * step + step * 0.5,
                );
                let covering = output
                    .patches
                    .iter()
                    .filter(|p| {
                        point.x >= p.origin.x
                            && point.x < p.origin.x + p.size
                            && point.y >= p.origin.y
                            && point.y < p.origin.y + p.size
                    })
                    .count();
                if covering == 0 {
                    holes += 1;
                }
                if covering > 1 {
                    overlaps += 1;
                }
            }
        }
        assert_eq!(holes, 0, "the traversal left holes");
        assert_eq!(overlaps, 0, "the traversal overlapped patches");
    }

    #[test]
    fn traversal_is_deterministic() {
        let config = config();
        let a = quadtree_traverse(&config, Vec2::new(10.0, -5.0));
        let b = quadtree_traverse(&config, Vec2::new(10.0, -5.0));
        assert_eq!(a.patches, b.patches);
    }

    #[test]
    fn near_camera_deep_levels_and_far_camera_stays_shallow() {
        let config = config();
        let near = quadtree_traverse(&config, Vec2::ZERO);
        let far = quadtree_traverse(&config, Vec2::splat(5000.0));
        let near_max = near.patches.iter().map(|p| p.level).max().unwrap();
        let far_max = far.patches.iter().map(|p| p.level).max().unwrap();
        assert!(near_max > far_max);
    }

    #[test]
    fn overflow_flag_signals_the_cpu_fallback() {
        let config = QuadtreeConfig {
            node_limit_per_level: 1,
            ..config()
        };
        let output = quadtree_traverse(&config, Vec2::ZERO);
        assert!(output.overflowed);
    }

    #[test]
    fn the_uniform_matches_the_shader_struct() {
        assert_eq!(QuadtreeUniform::min_size().get(), 40);
        let source = include_str!("../../shaders/water/cdlod_quadtree.wesl");
        for field in [
            "world_size",
            "root_size",
            "lod_base",
            "camera",
            "max_level",
            "node_limit",
            "roots_per_axis",
        ] {
            assert!(source.contains(&format!("{field}:")));
        }
        let uniform = QuadtreeUniform::new(&config(), Vec2::new(1.0, 2.0));
        assert_eq!(uniform.roots_per_axis, 4);
        assert_eq!(uniform.node_limit, 256);
    }

    #[test]
    fn the_swe_domain_uniform_matches_the_shader_struct() {
        assert_eq!(SweDomainUniform::min_size().get(), 32);
        let source = include_str!("../../shaders/water/cdlod_quadtree.wesl");
        for field in ["origin", "texel_size", "size", "node_size", "nodes_per_axis"] {
            assert!(source.contains(&format!("{field}:")));
        }
        assert!(source.contains("fn qt_count_wet("));
    }

    #[test]
    fn the_shader_limits_match_the_cpu_config() {
        let source = include_str!("../../shaders/water/cdlod_quadtree.wesl");
        let limit = QuadtreeConfig::default().node_limit_per_level;
        assert!(source.contains(&format!("const QT_MAX_NODES: u32 = {limit}u;")));
        let sides = CDLOD_GRID_SIZE - 1;
        let indices = sides * sides * 6;
        assert!(source.contains(&format!("const QT_PATCH_INDEX_COUNT: u32 = {indices}u;")));
    }
}
