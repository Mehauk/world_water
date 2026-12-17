use bevy::prelude::*;
use bevy_shader_kit::SdfVolume;

use crate::ocean::SeaViewer;
use crate::render::{WaterMaterial, WaterSurface};

#[derive(Component)]
pub struct WaterFoamBody {
    pub volume: SdfVolume,
    pub sdf: Handle<Image>,
    pub ready: bool,
}

pub fn sync_body_foam(
    surface: Option<Res<WaterSurface>>,
    viewer: Res<SeaViewer>,
    bodies: Query<(&GlobalTransform, &WaterFoamBody)>,
    mut materials: ResMut<Assets<WaterMaterial>>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some((global, body)) =
        bodies
            .iter()
            .filter(|(_, body)| body.ready)
            .min_by(|(left, _), (right, _)| {
                left.translation()
                    .distance_squared(viewer.position)
                    .total_cmp(&right.translation().distance_squared(viewer.position))
            })
    else {
        return;
    };
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let extension = &mut material.extension;
        extension.body_volume = SdfVolume {
            field_from_world: global.to_matrix().inverse(),
            ..body.volume
        };
        if extension.body_sdf != body.sdf {
            extension.body_sdf = body.sdf.clone();
            extension.body_foam = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::WaterMaterialExt;
    use bevy::pbr::StandardMaterial;

    fn app_with_viewer(position: Vec3) -> (App, Handle<WaterMaterial>) {
        let mut water_materials = Assets::<WaterMaterial>::default();
        let handle = water_materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt {
                body_foam: false,
                ..default()
            },
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(WaterSurface {
                material: handle.clone(),
                ring_materials: vec![],
            })
            .insert_resource(water_materials)
            .insert_resource(Assets::<Image>::default())
            .insert_resource(SeaViewer { position })
            .add_systems(Update, sync_body_foam);
        (app, handle)
    }

    fn bake(app: &mut App) -> Handle<Image> {
        app.world_mut()
            .resource_mut::<Assets<Image>>()
            .add(Image::default())
    }

    fn body(sdf: Handle<Image>, ready: bool) -> WaterFoamBody {
        WaterFoamBody {
            volume: default(),
            sdf,
            ready,
        }
    }

    #[test]
    fn the_console_toggle_survives_the_body_sync() {
        let (mut app, handle) = app_with_viewer(Vec3::ZERO);
        let sdf = bake(&mut app);
        app.world_mut()
            .spawn((GlobalTransform::default(), body(sdf.clone(), true)));
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(material.extension.body_sdf, sdf);
        assert!(
            material.extension.body_foam,
            "the first bake enables body foam"
        );

        app.world_mut()
            .resource_mut::<Assets<WaterMaterial>>()
            .get_mut(&handle)
            .unwrap()
            .extension
            .body_foam = false;
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert!(
            !material.extension.body_foam,
            "sync_body_foam must not re-enable body foam while the sdf is unchanged"
        );
    }

    #[test]
    fn the_closest_ready_body_wins() {
        let (mut app, handle) = app_with_viewer(Vec3::ZERO);
        let near = bake(&mut app);
        let far = bake(&mut app);
        let closest = app
            .world_mut()
            .spawn((
                GlobalTransform::from_translation(Vec3::X),
                body(near.clone(), false),
            ))
            .id();
        app.world_mut().spawn((
            GlobalTransform::from_translation(Vec3::X * 5.0),
            body(far.clone(), true),
        ));
        app.update();

        assert_eq!(
            app.world()
                .resource::<Assets<WaterMaterial>>()
                .get(&handle)
                .unwrap()
                .extension
                .body_sdf,
            far,
            "an unbaked body cannot claim the foam"
        );

        app.world_mut()
            .get_mut::<WaterFoamBody>(closest)
            .unwrap()
            .ready = true;
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(material.extension.body_sdf, near);
        assert!(material.extension.body_foam);
    }
}
