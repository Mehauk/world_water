use std::collections::HashMap;

use bevy::prelude::{IVec2, Image, UVec2, Vec2, Vec4};

pub const VT_TILE_INNER: u32 = 128;
pub const VT_TILE_BORDER: u32 = 1;
pub const VT_TILE_STRIDE: u32 = VT_TILE_INNER + 2 * VT_TILE_BORDER;
pub const VT_POOL_MIN: u32 = 1024;
pub const VT_POOL_MAX: u32 = 8192;
pub const VT_MAX_GRID: usize = 64;
pub const VT_LOD0_METRES_PER_PIXEL: f32 = 1.0;
pub const VT_LOD1_METRES_PER_PIXEL: f32 = 2.0;

pub fn vt_pool_size_is_valid(pool_size: u32) -> bool {
    pool_size >= VT_POOL_MIN && pool_size <= VT_POOL_MAX && pool_size.is_power_of_two()
}

pub fn vt_tiles_per_row(pool_size: u32) -> u32 {
    (pool_size / VT_TILE_STRIDE).min(VT_MAX_GRID as u32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileAddr {
    pub x: u16,
    pub y: u16,
}

impl TileAddr {
    pub fn new(x: u16, y: u16) -> Self {
        Self { x, y }
    }

    pub fn origin_pixels(self) -> UVec2 {
        UVec2::new(self.x as u32 * VT_TILE_STRIDE, self.y as u32 * VT_TILE_STRIDE)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VatLayout {
    pub pool_size: u32,
    pub tiles_per_row: u32,
}

impl VatLayout {
    pub fn new(pool_size: u32) -> Self {
        Self {
            pool_size,
            tiles_per_row: vt_tiles_per_row(pool_size),
        }
    }

    pub fn fits(&self, tile: TileAddr) -> bool {
        (tile.x as u32) < self.tiles_per_row && (tile.y as u32) < self.tiles_per_row
    }

    pub fn tile_grid_texels(&self) -> u32 {
        self.tiles_per_row * self.tiles_per_row
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitmaskTileAllocator {
    row_bits: [u64; VT_MAX_GRID],
    row_state: u64,
    grid: usize,
}

impl BitmaskTileAllocator {
    pub fn new(grid: usize) -> Self {
        let grid = grid.min(VT_MAX_GRID);
        let mut row_bits = [0u64; VT_MAX_GRID];
        let mut row_state = 0u64;
        for row in 0..grid {
            row_bits[row] = if grid == 64 {
                u64::MAX
            } else {
                (1u64 << grid) - 1
            };
            row_state |= 1u64 << row;
        }
        Self {
            row_bits,
            row_state,
            grid,
        }
    }

    pub fn for_pool(pool_size: u32) -> Self {
        Self::new(vt_tiles_per_row(pool_size) as usize)
    }

    pub fn grid(&self) -> usize {
        self.grid
    }

    pub fn allocate(&mut self) -> Option<TileAddr> {
        if self.row_state == 0 {
            return None;
        }
        let row = self.row_state.trailing_zeros() as usize;
        let bits = self.row_bits[row];
        let col = bits.trailing_zeros() as usize;
        self.row_bits[row] = bits & !(1u64 << col);
        if self.row_bits[row] == 0 {
            self.row_state &= !(1u64 << row);
        }
        Some(TileAddr::new(col as u16, row as u16))
    }

    pub fn free(&mut self, tile: TileAddr) -> bool {
        let row = tile.y as usize;
        let col = tile.x as usize;
        if row >= self.grid || col >= self.grid {
            return false;
        }
        let mask = 1u64 << col;
        if self.row_bits[row] & mask != 0 {
            return false;
        }
        self.row_bits[row] |= mask;
        self.row_state |= 1u64 << row;
        true
    }

    pub fn is_free(&self, tile: TileAddr) -> bool {
        let row = tile.y as usize;
        let col = tile.x as usize;
        if row >= self.grid || col >= self.grid {
            return false;
        }
        self.row_bits[row] & (1u64 << col) != 0
    }

    pub fn free_count(&self) -> usize {
        self.row_bits
            .iter()
            .map(|bits| bits.count_ones() as usize)
            .sum()
    }
}

pub const VT_LOD_LEVELS: u8 = 2;

pub fn vt_tile_world_size(lod: u8) -> f32 {
    let metres_per_pixel = match lod {
        0 => VT_LOD0_METRES_PER_PIXEL,
        _ => VT_LOD1_METRES_PER_PIXEL,
    };
    VT_TILE_INNER as f32 * metres_per_pixel
}

pub fn vt_world_tile_at(world_pos: Vec2, lod: u8) -> IVec2 {
    let size = vt_tile_world_size(lod) as i32;
    IVec2::new(
        world_pos.x.floor().div_euclid(size as f32) as i32,
        world_pos.y.floor().div_euclid(size as f32) as i32,
    )
}

pub fn vt_tile_uv(world: Vec2, lod: u8) -> Vec2 {
    let scaled = world / vt_tile_world_size(lod);
    scaled - scaled.floor()
}

pub fn vt_bilinear_taps(uv: Vec2) -> (IVec2, Vec2) {
    let inner = VT_TILE_INNER as f32;
    let f = (uv * inner - 0.5).clamp(Vec2::splat(-0.5), Vec2::splat(inner - 0.5));
    let lower = f.floor();
    (IVec2::new(lower.x as i32, lower.y as i32), f - lower)
}

pub fn vt_nearest_texel(uv: Vec2) -> UVec2 {
    let inner = VT_TILE_INNER as f32;
    let index = (uv * inner)
        .floor()
        .clamp(Vec2::ZERO, Vec2::splat(inner - 1.0));
    UVec2::new(index.x as u32, index.y as u32)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VatEntryKind {
    Empty,
    Tile { lod: u8 },
    Flat { height: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VatEntry {
    pub pool: TileAddr,
    pub kind: VatEntryKind,
}

impl VatEntry {
    pub const EMPTY: VatEntry = VatEntry {
        pool: TileAddr { x: 0, y: 0 },
        kind: VatEntryKind::Empty,
    };

    pub fn tile(pool: TileAddr, lod: u8) -> Self {
        Self {
            pool,
            kind: VatEntryKind::Tile { lod },
        }
    }

    pub fn flat(pool: TileAddr, height: f32) -> Self {
        Self {
            pool,
            kind: VatEntryKind::Flat { height },
        }
    }

    pub fn is_empty(&self) -> bool {
        matches!(self.kind, VatEntryKind::Empty)
    }

    pub fn to_texel(self) -> Vec4 {
        match self.kind {
            VatEntryKind::Empty => Vec4::ZERO,
            VatEntryKind::Tile { lod } => Vec4::new(
                self.pool.x as f32 + 1.0,
                self.pool.y as f32 + 1.0,
                lod as f32,
                1.0,
            ),
            VatEntryKind::Flat { height } => Vec4::new(0.0, 0.0, height, 2.0),
        }
    }

    pub fn from_texel(texel: Vec4) -> Self {
        match texel.w as u32 {
            1 => Self {
                pool: TileAddr::new((texel.x - 1.0).round() as u16, (texel.y - 1.0).round() as u16),
                kind: VatEntryKind::Tile { lod: texel.z as u8 },
            },
            2 => Self {
                pool: TileAddr::new(0, 0),
                kind: VatEntryKind::Flat { height: texel.z },
            },
            _ => Self::EMPTY,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VirtualAddressTable {
    pub layout: VatLayout,
    pub world_min: IVec2,
    pub span: u32,
    entries: Vec<VatEntry>,
}

impl VirtualAddressTable {
    pub fn new(layout: VatLayout, world_min: IVec2, span: u32) -> Self {
        Self {
            layout,
            world_min,
            span,
            entries: vec![VatEntry::EMPTY; (span as usize) * (span as usize)],
        }
    }

    fn slot(&self, world_tile: IVec2) -> Option<usize> {
        let dx = world_tile.x - self.world_min.x;
        let dy = world_tile.y - self.world_min.y;
        if dx < 0 || dy < 0 || dx >= self.span as i32 || dy >= self.span as i32 {
            return None;
        }
        Some(dy as usize * self.span as usize + dx as usize)
    }

    pub fn lookup(&self, world_pos: Vec2) -> VatEntry {
        let tile = vt_world_tile_at(world_pos, 0);
        self.slot(tile).map(|i| self.entries[i]).unwrap_or(VatEntry::EMPTY)
    }

    pub fn insert(&mut self, world_pos: Vec2, entry: VatEntry) -> bool {
        let lod = match entry.kind {
            VatEntryKind::Tile { lod } => lod,
            _ => 0,
        };
        let tile = vt_world_tile_at(world_pos, lod);
        let coverage = if lod == 0 { 1 } else { 2 };
        let base = IVec2::new(tile.x * coverage, tile.y * coverage);
        let mut wrote = false;
        for dy in 0..coverage {
            for dx in 0..coverage {
                if let Some(slot) = self.slot(base + IVec2::new(dx, dy)) {
                    self.entries[slot] = entry;
                    wrote = true;
                }
            }
        }
        wrote
    }

    pub fn remove(&mut self, world_pos: Vec2) -> bool {
        let lod0 = vt_world_tile_at(world_pos, 0);
        let Some(slot) = self.slot(lod0) else {
            return false;
        };
        let entry = self.entries[slot];
        if entry.is_empty() {
            return false;
        }
        let lod = match entry.kind {
            VatEntryKind::Tile { lod } => lod,
            _ => 0,
        };
        let coverage = if lod == 0 { 1 } else { 2 };
        let tile = vt_world_tile_at(world_pos, lod);
        let base = IVec2::new(tile.x * coverage, tile.y * coverage);
        let mut removed = false;
        for dy in 0..coverage {
            for dx in 0..coverage {
                if let Some(here) = self.slot(base + IVec2::new(dx, dy)) {
                    if self.entries[here] == entry {
                        self.entries[here] = VatEntry::EMPTY;
                        removed = true;
                    }
                }
            }
        }
        removed
    }

    pub fn write_into(&self, image: &mut Image) {
        let data = image.data.as_mut().expect("vat image data");
        for (i, entry) in self.entries.iter().enumerate() {
            for (k, value) in entry.to_texel().to_array().iter().enumerate() {
                let offset = (i * 4 + k) * 4;
                data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    }

    pub fn read_from(&mut self, image: &Image) {
        let data = image.data.as_ref().expect("vat image data");
        for (i, entry) in self.entries.iter_mut().enumerate() {
            let mut parts = [0.0f32; 4];
            for (k, value) in parts.iter_mut().enumerate() {
                let offset = (i * 4 + k) * 4;
                *value = f32::from_le_bytes(data[offset..offset + 4].try_into().unwrap());
            }
            *entry = VatEntry::from_texel(Vec4::from_array(parts));
        }
    }
}

fn tile_key(world: IVec2) -> i64 {
    ((world.x as i64) << 32) | world.y as u64 as i64
}

#[derive(Clone, Debug)]
pub struct SecondaryPageTable {
    baked: Vec<VatEntry>,
    grid: u32,
    origin: IVec2,
    runtime: HashMap<i64, VatEntry>,
    pub blend_band: u32,
}

impl SecondaryPageTable {
    pub fn new(baked: Vec<VatEntry>) -> Self {
        Self::with_origin(baked, IVec2::ZERO)
    }

    pub fn with_origin(baked: Vec<VatEntry>, origin: IVec2) -> Self {
        let grid = (baked.len() as f32).sqrt().round() as u32;
        Self {
            baked,
            grid,
            origin,
            runtime: HashMap::new(),
            blend_band: 1,
        }
    }

    pub fn origin(&self) -> IVec2 {
        self.origin
    }

    pub fn publish(&mut self, world: IVec2, entry: VatEntry) {
        self.runtime.insert(tile_key(world), entry);
    }

    pub fn revoke(&mut self, world: IVec2) {
        self.runtime.remove(&tile_key(world));
    }

    pub fn clear_runtime(&mut self) {
        self.runtime.clear();
    }

    pub fn resolve(&self, world: IVec2) -> VatEntry {
        match self.runtime.get(&tile_key(world)) {
            Some(entry) => *entry,
            None => self.baked_at(world),
        }
    }

    pub fn baked_at(&self, world: IVec2) -> VatEntry {
        if self.baked.is_empty() || self.grid == 0 {
            return VatEntry::EMPTY;
        }
        let local = world - self.origin;
        let x = local.x.rem_euclid(self.grid as i32) as usize;
        let y = local.y.rem_euclid(self.grid as i32) as usize;
        self.baked[y * self.grid as usize + x]
    }

    pub fn is_runtime(&self, world: IVec2) -> bool {
        self.runtime.contains_key(&tile_key(world))
    }

    pub fn blend_weight(&self, world: IVec2) -> f32 {
        if !self.is_runtime(world) {
            return 0.0;
        }
        let band = self.blend_band.max(1) as i32;
        let mut distance = band + 1;
        for radius in 1..=band {
            let ring_clear = (-radius..=radius).all(|dy| {
                (-radius..=radius).all(|dx| self.is_runtime(world + IVec2::new(dx, dy)))
            });
            if !ring_clear {
                distance = radius;
                break;
            }
        }
        let t = (distance as f32 / (band as f32 + 1.0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_geometry_matches_stride_arithmetic() {
        assert_eq!(VT_TILE_STRIDE, 130);
        assert_eq!(vt_tiles_per_row(8192), 63);
        assert_eq!(vt_tiles_per_row(4096), 31);
        assert_eq!(vt_tiles_per_row(2048), 15);
        assert_eq!(vt_tiles_per_row(1024), 7);
        assert!(vt_tiles_per_row(8192) as u32 * VT_TILE_STRIDE <= 8192);
    }

    #[test]
    fn vat_layout_bounds_the_tile_grid() {
        let layout = VatLayout::new(8192);
        assert!(layout.fits(TileAddr::new(62, 62)));
        assert!(!layout.fits(TileAddr::new(63, 0)));
        assert_eq!(layout.tile_grid_texels(), 63 * 63);
    }

    #[test]
    fn tile_origin_uses_padded_stride() {
        assert_eq!(TileAddr::new(0, 0).origin_pixels(), UVec2::new(0, 0));
        assert_eq!(TileAddr::new(2, 1).origin_pixels(), UVec2::new(260, 130));
    }

    #[test]
    fn allocator_exhausts_and_refuses() {
        let mut alloc = BitmaskTileAllocator::new(4);
        for i in 0..16 {
            let tile = alloc.allocate().expect("tile available");
            assert_eq!(tile.y as usize * 4 + tile.x as usize, i);
        }
        assert_eq!(alloc.free_count(), 0);
        assert!(alloc.allocate().is_none());
    }

    #[test]
    fn allocator_returns_first_free_tile() {
        let mut alloc = BitmaskTileAllocator::new(4);
        let all: Vec<TileAddr> = (0..16).filter_map(|_| alloc.allocate()).collect();
        assert!(alloc.free(all[15]));
        assert!(alloc.free(all[5]));
        assert_eq!(alloc.allocate(), Some(all[5]));
        assert_eq!(alloc.allocate(), Some(all[15]));
        assert!(alloc.allocate().is_none());
    }

    #[test]
    fn allocator_rejects_double_free_and_out_of_range() {
        let mut alloc = BitmaskTileAllocator::new(2);
        let tile = alloc.allocate().unwrap();
        assert!(alloc.free(tile));
        assert!(!alloc.free(tile));
        assert!(!alloc.free(TileAddr::new(2, 0)));
        assert!(!alloc.free(TileAddr::new(0, 9)));
    }

    #[test]
    fn allocator_never_hands_out_a_used_tile_under_random_churn() {
        let mut alloc = BitmaskTileAllocator::new(8);
        let mut held: Vec<TileAddr> = Vec::new();
        let mut state: u64 = 0x5DEECE66D;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for _ in 0..2000 {
            if next() % 3 == 0 || held.is_empty() {
                if let Some(tile) = alloc.allocate() {
                    assert!(!held.contains(&tile), "double allocation of {tile:?}");
                    assert!(alloc.is_free(tile) == false);
                    held.push(tile);
                }
            } else {
                let pick = next() % held.len();
                let tile = held.swap_remove(pick);
                assert!(alloc.free(tile));
            }
        }
        let mut expected_free = 64usize;
        expected_free -= held.len();
        assert_eq!(alloc.free_count(), expected_free);
    }

    #[test]
    fn allocator_matches_pool_grid() {
        let alloc = BitmaskTileAllocator::for_pool(8192);
        assert_eq!(alloc.grid(), 63);
        let alloc = BitmaskTileAllocator::for_pool(1024);
        assert_eq!(alloc.grid(), 7);
    }

    #[test]
    fn world_tile_mapping_uses_lod_tile_sizes() {
        assert_eq!(vt_tile_world_size(0), 128.0);
        assert_eq!(vt_tile_world_size(1), 256.0);
        assert_eq!(vt_world_tile_at(Vec2::new(129.0, -1.0), 0), IVec2::new(1, -1));
        assert_eq!(vt_world_tile_at(Vec2::new(513.0, 1025.0), 1), IVec2::new(2, 4));
    }

    #[test]
    fn tile_uv_wraps_once_per_lod_tile() {
        assert_eq!(vt_tile_uv(Vec2::new(64.0, 32.0), 0), Vec2::new(0.5, 0.25));
        assert_eq!(vt_tile_uv(Vec2::new(128.0, 0.0), 0), Vec2::ZERO);
        assert_eq!(vt_tile_uv(Vec2::new(128.0, 0.0), 1), Vec2::new(0.5, 0.0));
        assert_eq!(vt_tile_uv(Vec2::new(256.0, 0.0), 1), Vec2::ZERO);
        assert_eq!(vt_tile_uv(Vec2::new(384.0, 0.0), 1), Vec2::new(0.5, 0.0));
        assert_eq!(
            vt_tile_uv(Vec2::new(-1.0, 0.0), 0),
            Vec2::new(127.0 / 128.0, 0.0)
        );
    }

    #[test]
    fn bilinear_taps_use_texel_centres_and_reach_the_border() {
        let (lower, blend) = vt_bilinear_taps(Vec2::ZERO);
        assert_eq!(lower, IVec2::new(-1, -1));
        assert_eq!(blend, Vec2::splat(0.5));
        let (lower, blend) = vt_bilinear_taps(Vec2::splat(1.0));
        assert_eq!(lower, IVec2::new(127, 127));
        assert_eq!(blend, Vec2::splat(0.5));
        let (lower, blend) = vt_bilinear_taps(Vec2::splat(0.5));
        assert_eq!(lower, IVec2::new(63, 63));
        assert_eq!(blend, Vec2::splat(0.5));
        let (lower, blend) = vt_bilinear_taps(Vec2::new(0.5 / 128.0, 1.5 / 128.0));
        assert_eq!(lower, IVec2::new(0, 1));
        assert_eq!(blend, Vec2::ZERO);
        for i in 0..=64 {
            let (lower, _) = vt_bilinear_taps(Vec2::splat(i as f32 / 64.0));
            assert!(
                lower.x >= -1 && lower.x + 1 <= VT_TILE_INNER as i32,
                "taps stay within the bordered tile"
            );
        }
    }

    #[test]
    fn nearest_texel_never_blends_across_texels() {
        assert_eq!(vt_nearest_texel(Vec2::ZERO), UVec2::new(0, 0));
        assert_eq!(vt_nearest_texel(Vec2::splat(1.0)), UVec2::new(127, 127));
        assert_eq!(vt_nearest_texel(Vec2::new(0.5, 0.25)), UVec2::new(64, 32));
        assert_eq!(vt_nearest_texel(Vec2::new(0.9999, 0.0)), UVec2::new(127, 0));
    }

    #[test]
    fn vat_entry_texels_round_trip() {
        let entries = [
            VatEntry::EMPTY,
            VatEntry::tile(TileAddr::new(3, 61), 0),
            VatEntry::tile(TileAddr::new(62, 0), 1),
            VatEntry::flat(TileAddr::new(0, 0), 12.5),
        ];
        for entry in entries {
            assert_eq!(VatEntry::from_texel(entry.to_texel()), entry);
        }
    }

    #[test]
    fn vat_texel_flags_match_the_shader_contract() {
        assert_eq!(VatEntry::EMPTY.to_texel(), Vec4::ZERO);
        let tile = VatEntry::tile(TileAddr::new(0, 0), 1).to_texel();
        assert_eq!(tile.w, 1.0);
        assert!(tile.x >= 1.0 && tile.y >= 1.0);
        assert_eq!(tile.z, 1.0);
        let flat = VatEntry::flat(TileAddr::new(9, 9), 3.5).to_texel();
        assert_eq!(flat.w, 2.0);
        assert_eq!(flat.z, 3.5);
    }

    #[test]
    fn vat_lookup_and_window_bounds() {
        let layout = VatLayout::new(2048);
        let mut vat = VirtualAddressTable::new(layout, IVec2::new(-4, -4), 8);
        assert!(vat.lookup(Vec2::new(0.0, 0.0)).is_empty());
        assert!(vat.insert(Vec2::new(0.0, 0.0), VatEntry::tile(TileAddr::new(1, 1), 0)));
        assert_eq!(
            vat.lookup(Vec2::new(100.0, 0.0)),
            VatEntry::tile(TileAddr::new(1, 1), 0)
        );
        assert!(vat.lookup(Vec2::new(100.0, -100.0)).is_empty());
        assert!(vat.lookup(Vec2::new(100_000.0, 0.0)).is_empty());
        assert!(!vat.insert(Vec2::new(100_000.0, 0.0), VatEntry::tile(TileAddr::new(2, 2), 0)));
        assert!(vat.remove(Vec2::new(0.0, 0.0)));
        assert!(vat.lookup(Vec2::new(0.0, 0.0)).is_empty());
    }

    #[test]
    fn lod1_entry_covers_four_lod0_slots() {
        let layout = VatLayout::new(2048);
        let mut vat = VirtualAddressTable::new(layout, IVec2::ZERO, 8);
        let entry = VatEntry::tile(TileAddr::new(5, 5), 1);
        assert!(vat.insert(Vec2::new(600.0, 600.0), entry));
        for (x, y) in [(512.0, 512.0), (700.0, 512.0), (512.0, 700.0), (700.0, 700.0)] {
            assert_eq!(vat.lookup(Vec2::new(x, y)), entry);
        }
        assert!(vat.lookup(Vec2::new(800.0, 600.0)).is_empty());
        let corners = [
            (576.0, 576.0),
            (704.0, 576.0),
            (576.0, 704.0),
            (704.0, 704.0),
        ];
        let uvs: Vec<Vec2> = corners
            .iter()
            .map(|(x, y)| vt_tile_uv(Vec2::new(*x, *y), 1))
            .collect();
        assert_eq!(
            uvs,
            vec![
                Vec2::new(0.25, 0.25),
                Vec2::new(0.75, 0.25),
                Vec2::new(0.25, 0.75),
                Vec2::new(0.75, 0.75),
            ],
            "the four lod0 slots sample four distinct quarters of the lod1 tile"
        );
    }

    #[test]
    fn removing_an_lod1_entry_clears_all_four_slots() {
        let layout = VatLayout::new(2048);
        let mut vat = VirtualAddressTable::new(layout, IVec2::ZERO, 8);
        let entry = VatEntry::tile(TileAddr::new(5, 5), 1);
        assert!(vat.insert(Vec2::new(600.0, 600.0), entry));
        assert!(vat.remove(Vec2::new(700.0, 700.0)));
        for (x, y) in [(512.0, 512.0), (700.0, 512.0), (512.0, 700.0), (700.0, 700.0)] {
            assert!(
                vat.lookup(Vec2::new(x, y)).is_empty(),
                "no slot may keep pointing at the freed tile: {x},{y}"
            );
        }
        assert!(!vat.remove(Vec2::new(600.0, 600.0)));
    }

    #[test]
    fn vat_image_round_trips_through_texels() {
        let layout = VatLayout::new(1024);
        let mut vat = VirtualAddressTable::new(layout, IVec2::ZERO, 4);
        vat.insert(Vec2::new(0.0, 0.0), VatEntry::tile(TileAddr::new(2, 3), 0));
        vat.insert(Vec2::new(128.0, 0.0), VatEntry::flat(TileAddr::new(0, 0), -0.25));
        let mut image = Image::new(
            bevy::render::render_resource::Extent3d {
                width: vat.span,
                height: vat.span,
                depth_or_array_layers: 1,
            },
            bevy::render::render_resource::TextureDimension::D2,
            vec![0u8; (vat.span as usize) * (vat.span as usize) * 16],
            bevy::render::render_resource::TextureFormat::Rgba32Float,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        vat.write_into(&mut image);
        let mut restored = VirtualAddressTable::new(layout, IVec2::ZERO, 4);
        restored.read_from(&image);
        assert_eq!(
            restored.lookup(Vec2::new(0.0, 0.0)),
            VatEntry::tile(TileAddr::new(2, 3), 0)
        );
        assert_eq!(
            restored.lookup(Vec2::new(128.0, 0.0)),
            VatEntry::flat(TileAddr::new(0, 0), -0.25)
        );
        assert!(restored.lookup(Vec2::new(256.0, 0.0)).is_empty());
    }

    #[test]
    fn the_shader_reads_dryness_from_the_distance_pool() {
        let source = include_str!("../shaders/water/vt.wesl");
        let body = source
            .split("fn vt_vertex_dry")
            .nth(1)
            .expect("dry test present")
            .split("\nfn ")
            .next()
            .expect("dry test body");
        assert!(
            body.contains("vt_sample_distance"),
            "dryness is the signed distance sign, not a height threshold"
        );
        assert!(
            !source.contains("vt_dry_count"),
            "height <= 0 is a surface level, not dryness"
        );
    }

    #[test]
    fn the_shader_samples_material_ids_with_the_nearest_texel() {
        let source = include_str!("../shaders/water/vt.wesl");
        let body = source
            .split("fn vt_sample_material_id")
            .nth(1)
            .expect("material sampler present")
            .split("\nfn ")
            .next()
            .expect("material sampler body");
        assert!(
            body.contains("vt_nearest("),
            "material ids must come from one texel"
        );
        assert!(
            !body.contains("vt_bilinear("),
            "interpolating ids blends body ids"
        );
    }

    #[test]
    fn the_secondary_table_falls_back_to_baked_pages() {
        let baked = vec![VatEntry::tile(TileAddr::new(1, 1), 0); 16];
        let mut table = SecondaryPageTable::new(baked);
        let baked_entry = VatEntry::tile(TileAddr::new(1, 1), 0);
        assert_eq!(table.resolve(IVec2::new(3, 3)), baked_entry);
        let runtime = VatEntry::tile(TileAddr::new(2, 2), 0);
        table.publish(IVec2::new(3, 3), runtime);
        assert_eq!(table.resolve(IVec2::new(3, 3)), runtime, "runtime pages shadow the baked ones");
        table.revoke(IVec2::new(3, 3));
        assert_eq!(table.resolve(IVec2::new(3, 3)), baked_entry);
        table.publish(IVec2::new(2, 2), runtime);
        table.clear_runtime();
        assert_eq!(
            table.resolve(IVec2::new(2, 2)),
            baked_entry,
            "clearing the runtime layer reverts to baked water everywhere"
        );
    }

    #[test]
    fn the_border_band_blends_runtime_over_baked() {
        let baked = vec![VatEntry::tile(TileAddr::new(0, 1), 0); 64];
        let mut table = SecondaryPageTable::new(baked);
        for y in 4..12 {
            for x in 4..12 {
                table.publish(IVec2::new(x, y), VatEntry::tile(TileAddr::new(1, 0), 0));
            }
        }
        assert_eq!(table.blend_weight(IVec2::new(8, 8)), 1.0, "deep inside the runtime domain");
        assert_eq!(table.blend_weight(IVec2::new(0, 0)), 0.0, "far outside it");
        let edge = table.blend_weight(IVec2::new(4, 8));
        assert!(edge > 0.0 && edge < 1.0, "the border tile blends: {edge}");
    }
}
