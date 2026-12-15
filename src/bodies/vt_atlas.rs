use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, ShaderType, TextureDimension, TextureFormat},
};

use crate::bodies::bake::BakedWaterField;
use crate::bodies::vt::{
    BitmaskTileAllocator, SecondaryPageTable, VT_POOL_MIN, VT_TILE_BORDER, VT_TILE_INNER,
    VT_TILE_STRIDE, VatEntry, VatLayout, VirtualAddressTable, vt_tile_world_size,
    vt_world_tile_at,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType, Reflect)]
pub struct VtFrameParams {
    pub world_min: IVec2,
    pub span: u32,
    pub tile_world_size: f32,
    pub pad0: u32,
    pub lod1_world_size: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VtAtlasConfig {
    pub pool_size: u32,
    pub world_min: IVec2,
    pub span: u32,
}

impl VtAtlasConfig {
    pub fn covering(world_min: Vec2, world_max: Vec2) -> Self {
        let min = vt_world_tile_at(world_min, 0);
        let max = vt_world_tile_at(world_max, 0);
        let span = (max.x - min.x + 1).max(max.y - min.y + 1).max(1) as u32;
        Self {
            pool_size: VT_POOL_MIN,
            world_min: min,
            span,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct VtTexel {
    height: f32,
    flow: Vec2,
    distance: f32,
    material: f32,
    blend: f32,
}

pub struct WaterVtAtlas {
    pub frame: VtFrameParams,
    pub vat: Handle<Image>,
    pub height_pool: Handle<Image>,
    pub flow_pool: Handle<Image>,
    pub distance_pool: Handle<Image>,
    pub material_pool: Handle<Image>,
    pub pages: SecondaryPageTable,
    pub vat_table: VirtualAddressTable,
    allocator: BitmaskTileAllocator,
    pub tiles: u32,
}

impl WaterVtAtlas {
    pub fn build(
        field: &BakedWaterField,
        images: &mut Assets<Image>,
        config: VtAtlasConfig,
    ) -> Self {
        let layout = VatLayout::new(config.pool_size);
        let span = config.span.max(1);
        let mut vat_table = VirtualAddressTable::new(layout, config.world_min, span);
        let mut baked = vec![VatEntry::EMPTY; (span * span) as usize];
        let mut allocator = BitmaskTileAllocator::new(layout.tiles_per_row as usize);
        let lod0 = vt_tile_world_size(0);
        let pixel = lod0 / VT_TILE_INNER as f32;
        let size = config.pool_size;
        let mut height = vec![0u8; pool_bytes(size, 1)];
        let mut flow = vec![0u8; pool_bytes(size, 2)];
        let mut distance = vec![0u8; pool_bytes(size, 1)];
        let mut material = vec![0u8; pool_bytes(size, 2)];
        let mut tiles = 0u32;
        for dy in 0..span {
            for dx in 0..span {
                let tile = config.world_min + IVec2::new(dx as i32, dy as i32);
                if !tile_holds_water(field, tile, lod0) {
                    continue;
                }
                let Some(addr) = allocator.allocate() else {
                    continue;
                };
                let origin = addr.origin_pixels();
                let corner = tile.as_vec2() * lod0;
                for sy in 0..VT_TILE_STRIDE {
                    for sx in 0..VT_TILE_STRIDE {
                        let inner = vec2(sx as f32, sy as f32) - Vec2::splat(VT_TILE_BORDER as f32);
                        let world = corner + (inner + Vec2::splat(0.5)) * pixel;
                        let texel = field_texel(field, world);
                        let at = origin + UVec2::new(sx, sy);
                        put(&mut height, size, 1, at, &[texel.height]);
                        put(&mut flow, size, 2, at, &[texel.flow.x, texel.flow.y]);
                        put(&mut distance, size, 1, at, &[texel.distance]);
                        put(&mut material, size, 2, at, &[texel.material, texel.blend]);
                    }
                }
                let entry = VatEntry::tile(addr, 0);
                vat_table.insert(corner + Vec2::splat(lod0 * 0.5), entry);
                baked[(dy * span + dx) as usize] = entry;
                tiles += 1;
            }
        }
        let mut pages = SecondaryPageTable::with_origin(baked, config.world_min);
        pages.blend_band = 2;
        let mut vat = pool_image(span, TextureFormat::Rgba32Float, vat_bytes(span));
        vat_table.write_into(&mut vat);
        Self {
            frame: VtFrameParams {
                world_min: config.world_min,
                span,
                tile_world_size: lod0,
                pad0: 0,
                lod1_world_size: vt_tile_world_size(1),
            },
            vat: images.add(vat),
            height_pool: images.add(pool_image(size, TextureFormat::R32Float, height)),
            flow_pool: images.add(pool_image(size, TextureFormat::Rg32Float, flow)),
            distance_pool: images.add(pool_image(size, TextureFormat::R32Float, distance)),
            material_pool: images.add(pool_image(size, TextureFormat::Rg32Float, material)),
            pages,
            vat_table,
            allocator,
            tiles,
        }
    }

    pub fn covers(&self, world: Vec2) -> bool {
        !self.vat_table.lookup(world).is_empty()
    }

    pub fn free_tiles(&self) -> usize {
        self.allocator.free_count()
    }
}

fn pool_bytes(pool_size: u32, channels: usize) -> usize {
    (pool_size as usize) * (pool_size as usize) * channels * 4
}

fn vat_bytes(span: u32) -> Vec<u8> {
    vec![0u8; (span as usize) * (span as usize) * 16]
}

fn pool_image(size: u32, format: TextureFormat, data: Vec<u8>) -> Image {
    Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        format,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    )
}

fn put(pool: &mut [u8], pool_size: u32, channels: usize, at: UVec2, values: &[f32]) {
    let stride = channels * 4;
    let offset = (at.y as usize * pool_size as usize + at.x as usize) * stride;
    for (channel, value) in values.iter().take(channels).enumerate() {
        let start = offset + channel * 4;
        pool[start..start + 4].copy_from_slice(&value.to_le_bytes());
    }
}

fn field_cell(field: &BakedWaterField, world: Vec2) -> Option<usize> {
    let spec = &field.spec;
    let cell = (world - spec.bounds_min) / spec.texel() - Vec2::splat(0.5);
    let x = cell.x.floor();
    let y = cell.y.floor();
    let last = spec.resolution as f32 - 1.0;
    if x < 0.0 || y < 0.0 || x > last || y > last {
        return None;
    }
    Some(field.index(x as u32, y as u32))
}

fn field_texel(field: &BakedWaterField, world: Vec2) -> VtTexel {
    let Some(cell) = field_cell(field, world) else {
        return VtTexel::default();
    };
    VtTexel {
        height: field.height[cell],
        flow: field.flow[cell],
        distance: field.distance[cell],
        material: field.material_id[cell] as f32,
        blend: 0.0,
    }
}

fn tile_holds_water(field: &BakedWaterField, tile: IVec2, lod0: f32) -> bool {
    let corner = tile.as_vec2() * lod0;
    let spec = &field.spec;
    let texel = spec.texel();
    let start = ((corner - spec.bounds_min) / texel - Vec2::splat(0.5))
        .ceil()
        .max(Vec2::ZERO);
    let end = ((corner + Vec2::splat(lod0) - spec.bounds_min) / texel - Vec2::splat(0.5))
        .floor()
        .min(Vec2::splat(spec.resolution as f32 - 1.0));
    if end.x < start.x || end.y < start.y {
        return false;
    }
    let mut y = start.y as u32;
    while y <= end.y as u32 {
        let mut x = start.x as u32;
        while x <= end.x as u32 {
            if field.material_id[field.index(x, y)] != 0 {
                return true;
            }
            x += 1;
        }
        y += 1;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bodies::bake::WaterBakeSpec;
    use crate::bodies::vt::{vt_nearest_texel, vt_tile_uv};

    fn square_field() -> BakedWaterField {
        let spec = WaterBakeSpec::new(Vec2::splat(-64.0), Vec2::splat(64.0), 128);
        let count = 128 * 128;
        let mut field = BakedWaterField {
            spec,
            height: vec![0.0; count],
            flow: vec![Vec2::ZERO; count],
            distance: vec![-1.0; count],
            material_id: vec![0; count],
        };
        for y in 32..96 {
            for x in 32..96 {
                let cell = field.index(x, y);
                field.height[cell] = 2.0;
                field.flow[cell] = Vec2::X;
                field.distance[cell] = 5.0;
                field.material_id[cell] = 3;
            }
        }
        field
    }

    fn built() -> (WaterVtAtlas, Assets<Image>) {
        let field = square_field();
        let mut images = Assets::<Image>::default();
        let atlas = WaterVtAtlas::build(
            &field,
            &mut images,
            VtAtlasConfig::covering(Vec2::splat(-64.0), Vec2::splat(64.0)),
        );
        (atlas, images)
    }

    fn texel_at(images: &Assets<Image>, pool: &Handle<Image>, at: UVec2, channels: usize) -> Vec<f32> {
        let image = images.get(pool).expect("pool image");
        let data = image.data.as_ref().expect("pool data");
        let stride = channels * 4;
        let size = image.width();
        let offset = (at.y as usize * size as usize + at.x as usize) * stride;
        (0..channels)
            .map(|channel| {
                let start = offset + channel * 4;
                f32::from_le_bytes(data[start..start + 4].try_into().unwrap())
            })
            .collect()
    }

    fn pool_texel(
        atlas: &WaterVtAtlas,
        images: &Assets<Image>,
        pool: &Handle<Image>,
        world: Vec2,
        channels: usize,
    ) -> Vec<f32> {
        let entry = atlas.vat_table.lookup(world).to_texel();
        let origin = (entry.xy() - Vec2::ONE) * Vec2::splat(VT_TILE_STRIDE as f32);
        let inner = vt_nearest_texel(vt_tile_uv(world, 0));
        let at = origin.as_uvec2() + UVec2::new(1, 1) + inner;
        texel_at(images, pool, at, channels)
    }

    #[test]
    fn the_atlas_pages_only_the_wet_tiles() {
        let (atlas, images) = built();
        assert_eq!(atlas.tiles, 4, "the pond straddles four lod0 tiles");
        assert!(atlas.covers(Vec2::ZERO));
        assert!(!atlas.covers(vec2(-200.0, 0.0)), "ground no tile touches pages nothing");
        assert_eq!(atlas.free_tiles(), 7 * 7 - 4);
        let dry = pool_texel(&atlas, &images, &atlas.distance_pool, vec2(-60.0, 0.0), 1)[0];
        assert!(dry < 0.0, "dry ground inside a paged tile reads dry: {dry}");
    }

    #[test]
    fn the_pools_answer_the_shaders_addressing_exactly() {
        let (atlas, images) = built();
        let world = vec2(3.0, -5.0);
        assert!(
            (pool_texel(&atlas, &images, &atlas.height_pool, world, 1)[0] - 2.0).abs() < 1.0e-6,
            "the height pool must answer where the vat points"
        );
        let flow = pool_texel(&atlas, &images, &atlas.flow_pool, world, 2);
        assert!((flow[0] - 1.0).abs() < 1.0e-6 && flow[1].abs() < 1.0e-6);
        assert!(
            (pool_texel(&atlas, &images, &atlas.distance_pool, world, 1)[0] - 5.0).abs() < 1.0e-6
        );
        let material = pool_texel(&atlas, &images, &atlas.material_pool, world, 2);
        assert!((material[0] - 3.0).abs() < 1.0e-6, "the body id is the material channel");
        assert!(material[1].abs() < 1.0e-6, "baked pages carry no live blend");
    }

    #[test]
    fn the_bordered_stride_keeps_every_tile_inside_the_pool() {
        let (atlas, images) = built();
        let pool = images.get(&atlas.height_pool).expect("pool image");
        assert_eq!(pool.width(), VT_POOL_MIN);
        assert_eq!(pool.height(), VT_POOL_MIN);
        assert_eq!(
            pool.data.as_ref().expect("pool data").len(),
            (VT_POOL_MIN as usize) * (VT_POOL_MIN as usize) * 4
        );
    }

    #[test]
    fn the_frame_matches_the_virtual_address_table() {
        let (atlas, _) = built();
        assert_eq!(atlas.frame.world_min, IVec2::new(-1, -1));
        assert_eq!(atlas.frame.span, 2);
        assert_eq!(atlas.frame.tile_world_size, 128.0);
        assert_eq!(atlas.frame.lod1_world_size, 256.0);
    }
}
