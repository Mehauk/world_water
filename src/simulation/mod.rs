use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};

pub mod flood;
pub mod foam;
pub mod height_capture;
pub mod obstacles;
pub mod ripples;
pub mod surface_waves;
pub mod swe;
pub mod wake;
pub mod wake_height;

pub use flood::{FLOOD_DRY_DEPTH, FloodField, FloodParams, SweFloodField};
pub use height_capture::*;
pub use surface_waves::*;
pub use swe::*;

pub(crate) fn terrain_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Nearest,
        min_filter: ImageFilterMode::Nearest,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    })
}

pub fn terrain_field_image(resolution: UVec2, heights: &[f32], spill: &[f32]) -> Image {
    let data: Vec<u8> = heights
        .iter()
        .zip(spill)
        .flat_map(|(height, spill)| [height.to_le_bytes(), spill.to_le_bytes()].concat())
        .collect();
    let mut image = Image::new(
        Extent3d {
            width: resolution.x,
            height: resolution.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rg32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    image
}

pub fn scalar_field_image(resolution: UVec2, values: &[f32]) -> Image {
    let mut data = Vec::with_capacity(values.len() * 4);
    write_scalar_bytes(&mut data, values);
    let mut image = Image::new(
        Extent3d {
            width: resolution.x,
            height: resolution.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    image
}

pub fn scalar_field_matches(image: &Image, values: &[f32]) -> bool {
    image.data.as_ref().is_some_and(|bytes| {
        bytes.len() == values.len() * size_of::<f32>()
            && bytes
                .chunks_exact(size_of::<f32>())
                .zip(values)
                .all(|(chunk, value)| chunk == value.to_le_bytes())
    })
}

pub fn write_scalar_field(image: &mut Image, values: &[f32]) {
    let bytes = image.data.get_or_insert_with(Vec::new);
    write_scalar_bytes(bytes, values);
}

fn write_scalar_bytes(bytes: &mut Vec<u8>, values: &[f32]) {
    bytes.clear();
    bytes.reserve(values.len() * size_of::<f32>());
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

pub fn scalar_placeholder_image(images: &mut Assets<Image>, fill: f32) -> Handle<Image> {
    let mut image = Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        fill.to_le_bytes().to_vec(),
        TextureFormat::R32Float,
        RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = terrain_sampler();
    images.add(image)
}

#[derive(Default)]
pub struct ScalarFieldUpload {
    held: Option<(Handle<Image>, UVec2)>,
    seen: u64,
}

pub enum FieldUpdate {
    Fresh(Handle<Image>),
    Existing(Handle<Image>),
}

impl ScalarFieldUpload {
    pub fn is_current(&self, revision: u64) -> bool {
        self.seen == revision
    }

    pub fn sync(
        &mut self,
        revision: u64,
        resolution: UVec2,
        values: &[f32],
        images: &mut Assets<Image>,
    ) -> Option<FieldUpdate> {
        if self.seen == revision {
            return None;
        }
        self.seen = revision;
        if self
            .held
            .as_ref()
            .is_none_or(|(_, held)| *held != resolution)
        {
            let handle = images.add(scalar_field_image(resolution, values));
            self.held = Some((handle.clone(), resolution));
            return Some(FieldUpdate::Fresh(handle));
        }
        let handle = self.held.as_ref()?.0.clone();
        if let Some(mut image) = images.get_mut(&handle) {
            if !scalar_field_matches(&image, values) {
                write_scalar_field(&mut image, values);
            }
        }
        Some(FieldUpdate::Existing(handle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_upload_creates_an_image_then_reuses_it_across_revisions() {
        let mut images = Assets::<Image>::default();
        let mut upload = ScalarFieldUpload::default();
        let values = [0.0f32, 1.0, 2.0, 3.0];
        let FieldUpdate::Fresh(handle) = upload
            .sync(1, UVec2::splat(2), &values, &mut images)
            .expect("the first sync must create the image")
        else {
            panic!("the first sync must report a fresh image");
        };
        assert!(scalar_field_matches(images.get(&handle).unwrap(), &values));
        assert!(upload.is_current(1));
        assert!(
            upload
                .sync(1, UVec2::splat(2), &values, &mut images)
                .is_none(),
            "an unchanged revision must not touch the image"
        );
        let FieldUpdate::Existing(reused) = upload
            .sync(2, UVec2::splat(2), &[9.0; 4], &mut images)
            .expect("a revision bump must reuse the image")
        else {
            panic!("a revision bump must reuse the image");
        };
        assert_eq!(reused, handle);
        assert!(scalar_field_matches(
            images.get(&handle).unwrap(),
            &[9.0; 4]
        ));
    }

    #[test]
    fn the_upload_rebuilds_the_image_when_the_resolution_changes() {
        let mut images = Assets::<Image>::default();
        let mut upload = ScalarFieldUpload::default();
        let FieldUpdate::Fresh(first) = upload
            .sync(1, UVec2::splat(2), &[0.0; 4], &mut images)
            .expect("the first sync must create the image")
        else {
            panic!("the first sync must report a fresh image");
        };
        let FieldUpdate::Fresh(second) = upload
            .sync(2, UVec2::splat(4), &[0.0; 16], &mut images)
            .expect("a resolution change must rebuild the image")
        else {
            panic!("a resolution change must rebuild the image");
        };
        assert_ne!(first, second);
    }
}
