use bevy::prelude::*;
use bevy_shader_kit::SdfVolume;

use crate::ocean::SeaViewer;
use crate::render::{MAX_FOAM_BODIES, MAX_OBSTACLE_VOLUMES, WaterMaterial, WaterSurface};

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
    let mut ready: Vec<(f32, Mat4, &WaterFoamBody)> = bodies
        .iter()
        .filter(|(_, body)| body.ready)
        .map(|(global, body)| {
        (
            global.translation().distance_squared(viewer.position),
            global.to_matrix().inverse(),
            body,
        )
        })
        .collect();
    if ready.is_empty() {
        return;
    }
    ready.sort_by(|left, right| left.0.total_cmp(&right.0));
    let field = ready[0].2.sdf.clone();
    let mut volumes = [SdfVolume::default(); MAX_FOAM_BODIES];
    for (slot, (_, field_from_world, body)) in ready
        .iter()
        .filter(|candidate| candidate.2.sdf == field)
        .take(MAX_FOAM_BODIES)
        .enumerate()
    {
        volumes[slot] = SdfVolume {
            field_from_world: *field_from_world,
            ..body.volume
        };
    }
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let extension = &mut material.extension;
        extension.body_volumes = volumes;
        if extension.body_sdf != field {
            extension.body_sdf = field.clone();
            extension.body_foam = true;
        }
    }
}

pub struct ObstacleVolume {
    pub volume: SdfVolume,
    pub centre: Vec3,
}

#[derive(Resource, Default)]
pub struct ObstacleField {
    pub sdf: Handle<Image>,
    pub volumes: Vec<ObstacleVolume>,
}

pub fn sync_obstacle_foam(
    surface: Option<Res<WaterSurface>>,
    viewer: Res<SeaViewer>,
    field: Option<Res<ObstacleField>>,
    mut materials: ResMut<Assets<WaterMaterial>>,
    mut logged: Local<bool>,
) {
    let Some(surface) = surface else {
        return;
    };
    let Some(field) = field else {
        return;
    };
    if field.sdf == Handle::default() || field.volumes.is_empty() {
        return;
    }
    let mut near: Vec<(f32, SdfVolume)> = field
        .volumes
        .iter()
        .map(|obstacle| {
            (
                obstacle.centre.distance_squared(viewer.position),
                obstacle.volume,
            )
        })
        .collect();
    near.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut volumes = [SdfVolume::default(); MAX_OBSTACLE_VOLUMES];
    for (slot, (_, volume)) in near.into_iter().take(MAX_OBSTACLE_VOLUMES).enumerate() {
        volumes[slot] = volume;
    }
    if !*logged {
        *logged = true;
        let filled = volumes.iter().filter(|v| v.resolution.x > 0.0).count();
        info!(
            "obstacle foam bound to {} slots from field {:?} of {} volumes",
            filled,
            field.sdf.id(),
            field.volumes.len()
        );
    }
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        let extension = &mut material.extension;
        extension.obstacle_volumes = volumes;
        if extension.obstacle_sdf != field.sdf {
            extension.obstacle_sdf = field.sdf.clone();
            extension.obstacle_foam = true;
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
    fn the_four_nearest_hulls_share_one_field() {
        let (mut app, handle) = app_with_viewer(Vec3::ZERO);
        let shared = bake(&mut app);
        let other = bake(&mut app);
        let hull = SdfVolume {
            resolution: Vec3::splat(8.0),
            ..default()
        };
        for distance in [1.0, 3.0, 4.0, 5.0, 6.0] {
            app.world_mut().spawn((
                GlobalTransform::from_translation(Vec3::X * distance),
                WaterFoamBody {
                    volume: hull,
                    sdf: shared.clone(),
                    ready: true,
                },
            ));
        }
        app.world_mut().spawn((
            GlobalTransform::from_translation(Vec3::X * 2.5),
            WaterFoamBody {
                volume: hull,
                sdf: other,
                ready: true,
            },
        ));
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        let volumes = material.extension.body_volumes;
        assert_eq!(material.extension.body_sdf, shared);
        let slots: Vec<f32> = volumes
            .iter()
            .map(|volume| volume.field_from_world.w_axis.x)
            .collect();
        assert_eq!(
            slots,
            vec![-1.0, -3.0, -4.0, -5.0],
            "a hull baked into another field cannot join the array"
        );
        assert!(
            volumes.iter().all(|volume| volume.resolution.x > 0.0),
            "every slot carries a real volume"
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

    fn obstacle_app(viewer: Vec3) -> (App, Handle<WaterMaterial>) {
        let mut water_materials = Assets::<WaterMaterial>::default();
        let handle = water_materials.add(WaterMaterial {
            base: StandardMaterial::default(),
            extension: WaterMaterialExt::default(),
        });
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(WaterSurface {
                material: handle.clone(),
                ring_materials: vec![],
            })
            .insert_resource(water_materials)
            .insert_resource(Assets::<Image>::default())
            .insert_resource(SeaViewer { position: viewer })
            .insert_resource(ObstacleField::default())
            .add_systems(Update, sync_obstacle_foam);
        (app, handle)
    }

    fn obstacle(centre: Vec3) -> ObstacleVolume {
        ObstacleVolume {
            volume: SdfVolume {
                resolution: Vec3::splat(8.0),
                ..default()
            },
            centre,
        }
    }

    fn material_of(app: &App, handle: &Handle<WaterMaterial>) -> WaterMaterial {
        app.world()
            .resource::<Assets<WaterMaterial>>()
            .get(handle)
            .unwrap()
            .clone()
    }

    #[test]
    fn the_nearest_obstacles_take_the_slots() {
        let (mut app, handle) = obstacle_app(Vec3::ZERO);
        let sdf = app.world_mut().resource_mut::<Assets<Image>>().add(Image::default());
        app.world_mut()
            .resource_mut::<ObstacleField>()
            .sdf = sdf.clone();
        app.world_mut().resource_mut::<ObstacleField>().volumes = (1..=10)
            .map(|step| obstacle(Vec3::X * step as f32))
            .collect();
        app.update();

        let material = material_of(&app, &handle);
        assert_eq!(material.extension.obstacle_sdf, sdf);
        assert!(material.extension.obstacle_foam);
        let distances: Vec<f32> = material
            .extension
            .obstacle_volumes
            .iter()
            .map(|volume| volume.resolution.x)
            .collect();
        assert_eq!(
            distances,
            vec![8.0; MAX_OBSTACLE_VOLUMES],
            "every slot holds a real rock"
        );
        assert_eq!(
            material.extension.obstacle_volumes[0].resolution,
            Vec3::splat(8.0)
        );
    }

    #[test]
    fn an_empty_obstacle_field_leaves_the_material_alone() {
        let (mut app, handle) = obstacle_app(Vec3::ZERO);
        app.update();
        let material = material_of(&app, &handle);
        assert!(!material.extension.obstacle_foam);
        assert_eq!(material.extension.obstacle_sdf, Handle::default());
    }

    #[test]
    fn the_console_toggle_survives_the_obstacle_sync() {
        let (mut app, handle) = obstacle_app(Vec3::ZERO);
        let sdf = app.world_mut().resource_mut::<Assets<Image>>().add(Image::default());
        app.world_mut().resource_mut::<ObstacleField>().sdf = sdf;
        app.world_mut()
            .resource_mut::<ObstacleField>()
            .volumes = vec![obstacle(Vec3::X)];
        app.update();
        assert!(material_of(&app, &handle).extension.obstacle_foam);

        app.world_mut()
            .resource_mut::<Assets<WaterMaterial>>()
            .get_mut(&handle)
            .unwrap()
            .extension
            .obstacle_foam = false;
        app.update();
        assert!(
            !material_of(&app, &handle).extension.obstacle_foam,
            "sync_obstacle_foam must not re-enable foam while the field is unchanged"
        );
    }
}
