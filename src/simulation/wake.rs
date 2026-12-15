use std::collections::VecDeque;

use bevy::prelude::*;

use crate::boat::{Boat, BoatFleet, BoatSystems, HULL_BEAM, HULL_LENGTH};
use crate::render::{
    KELVIN_SLOPE, MAX_WAKE_NODES, MAX_WAKE_NODES_PER_HEAD, MAX_WAKE_SURGES, MAX_WAKES, WakeHead,
    WakeNode, WakeSet, WakeSurge, WaterMaterial, WaterSurface,
};

pub const WAKE_MARGIN: f32 = 8.0;

const HULL_FULL_SPEED: f32 = 6.0;
const SURGE_DROP_FRACTION: f32 = 0.4;
const SURGE_MIN_DROP: f32 = 0.3;
const SURGE_MIN_LAUNCH: f32 = 0.5;
const SURGE_LIFETIME_SCALE: f32 = 0.5;
const SURGE_DRAG: f32 = 0.35;
const SURGE_COOLDOWN: f32 = 1.0;
const MAX_TRAIL_SURGES: usize = 4;

#[derive(SystemSet, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WakeSystems {
    Trail,
    Pack,
}

#[derive(Component, Clone, Copy, Debug)]
pub struct WakeRig {
    pub beam: f32,
    pub length: f32,
    pub spacing: f32,
    pub lifetime: f32,
    pub gain: f32,
    pub full_speed: f32,
    pub width: f32,
    pub chop: f32,
    pub arm_slope: f32,
}

impl WakeRig {
    pub fn hull(beam: f32, length: f32, full_speed: f32) -> Self {
        Self {
            beam,
            length,
            spacing: (full_speed * 0.6).max(0.5),
            lifetime: 25.0,
            gain: 0.85,
            full_speed,
            width: 1.0,
            chop: 0.8,
            arm_slope: KELVIN_SLOPE,
        }
    }
}

#[derive(Component, Clone, Copy, Debug, Default)]
pub struct WakeStraddle;

#[derive(Component, Clone, Copy, Debug)]
pub struct WakeMotion {
    pub position: Vec2,
    pub heading: Vec2,
    pub speed: f32,
    pub breaks_surface: bool,
}

impl Default for WakeMotion {
    fn default() -> Self {
        Self {
            position: Vec2::ZERO,
            heading: Vec2::ZERO,
            speed: 0.0,
            breaks_surface: true,
        }
    }
}

#[derive(Component, Default)]
pub struct WakeTrail {
    nodes: VecDeque<WakeNode>,
    last: Option<Vec2>,
    surges: VecDeque<WakeSurge>,
    peak_speed: f32,
    surge_cooldown: f32,
}

impl WakeTrail {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn clear(&mut self) {
        self.nodes.clear();
        self.last = None;
    }

    fn advance(&mut self, node: WakeNode, rig: &WakeRig, motion: &WakeMotion, dt: f32) {
        let stride = self
            .last
            .is_none_or(|last| last.distance(node.position) >= rig.spacing);
        if stride || self.nodes.is_empty() {
            self.last = Some(node.position);
            self.nodes.push_front(node);
        } else {
            self.nodes[0] = node;
        }
        while self.nodes.len() > MAX_WAKE_NODES_PER_HEAD {
            self.nodes.pop_back();
        }
        self.settle();
        self.run_surges(rig, motion, dt);
    }

    fn run_surges(&mut self, rig: &WakeRig, motion: &WakeMotion, dt: f32) {
        let drag = SURGE_DRAG / (1.0 + 0.1 * rig.length);
        self.surge_cooldown = (self.surge_cooldown - dt).max(0.0);
        for surge in &mut self.surges {
            surge.age += dt;
            surge.position += surge.direction * surge.speed * dt;
            surge.speed *= (-drag * dt).exp();
        }
        self.surges.retain(|surge| surge.age < surge.lifetime);

        if !motion.breaks_surface {
            return;
        }
        self.peak_speed = self.peak_speed.max(motion.speed);
        let drop = self.peak_speed - motion.speed;
        if self.surge_cooldown > 0.0
            || self.peak_speed < rig.full_speed * SURGE_MIN_LAUNCH
            || drop < (self.peak_speed * SURGE_DROP_FRACTION).max(SURGE_MIN_DROP)
        {
            return;
        }
        self.surge_cooldown = SURGE_COOLDOWN;
        let speed = self.peak_speed;
        self.peak_speed = motion.speed;
        self.surges.push_back(WakeSurge {
            position: motion.position + motion.heading * rig.length * 0.5,
            direction: motion.heading,
            speed,
            initial_speed: speed,
            age: 0.0,
            lifetime: SURGE_LIFETIME_SCALE * speed / drag,
            beam: rig.beam,
            length: rig.length,
            gain: rig.gain,
            full_speed: rig.full_speed,
            ..default()
        });
        while self.surges.len() > MAX_TRAIL_SURGES {
            self.surges.pop_front();
        }
    }

    fn settle(&mut self) {
        let mut arc = 0.0;
        let mut last: Option<Vec2> = None;
        for index in 0..self.nodes.len() {
            if let Some(behind) = last {
                arc += behind.distance(self.nodes[index].position);
            }
            self.nodes[index].arc = arc;
            last = Some(self.nodes[index].position);
            let forward = match index {
                0 => self
                    .nodes
                    .get(1)
                    .map(|behind| self.nodes[0].position - behind.position),
                _ => Some(self.nodes[index - 1].position - self.nodes[index].position),
            };
            if let Some(step) = forward
                && step.length_squared() > 1.0e-8
            {
                self.nodes[index].tangent = step.normalize();
            }
        }
    }

    fn copy_into(&self, first: usize, now: f32, lifetime: f32, set: &mut WakeSet) -> usize {
        let room = (MAX_WAKE_NODES - first).min(MAX_WAKE_NODES_PER_HEAD);
        let live = self
            .nodes
            .iter()
            .take_while(|node| now - node.birth < lifetime)
            .count();
        let count = live.min(room);
        if count < 2 {
            return 0;
        }
        for (offset, node) in self.nodes.iter().take(count).enumerate() {
            set.nodes[first + offset] = *node;
        }
        count
    }
}

#[derive(Resource)]
pub struct WakeField {
    pub enabled: bool,
    pub set: WakeSet,
    pub movers: usize,
}

impl Default for WakeField {
    fn default() -> Self {
        Self {
            enabled: true,
            set: default(),
            movers: 0,
        }
    }
}

pub struct WakeCorePlugin;

impl Plugin for WakeCorePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<WakeField>()
            .configure_sets(Update, (WakeSystems::Trail, WakeSystems::Pack).chain())
            .add_systems(
                Update,
                (
                    advance_trails.in_set(WakeSystems::Trail),
                    pack_wakes.in_set(WakeSystems::Pack),
                ),
            )
            .add_observer(rig_hull)
            .add_systems(
                Update,
                steer_hulls
                    .after(BoatSystems::Sail)
                    .before(WakeSystems::Trail),
            )
            .add_systems(Update, publish_wakes.after(WakeSystems::Pack));
    }
}

fn advance_trails(time: Res<Time>, mut movers: Query<(&WakeRig, &WakeMotion, &mut WakeTrail)>) {
    let now = time.elapsed_secs();
    let dt = time.delta_secs();
    for (rig, motion, mut trail) in &mut movers {
        trail.advance(
            WakeNode {
                position: motion.position,
                tangent: motion.heading,
                birth: now,
                speed: motion.speed,
                arc: 0.0,
                beam: rig.beam,
            },
            rig,
            motion,
            dt,
        );
    }
}

fn pack_wakes(
    time: Res<Time>,
    mut field: ResMut<WakeField>,
    movers: Query<(&WakeRig, &WakeTrail)>,
) {
    let now = time.elapsed_secs();
    let mut set = WakeSet {
        time: now,
        ..default()
    };
    let mut ranked: Vec<(&WakeRig, &WakeTrail)> = Vec::new();
    let mut surges: Vec<WakeSurge> = Vec::new();
    if field.enabled {
        ranked.extend(movers.iter().filter(|(_, trail)| trail.len() >= 2));
        ranked.sort_by(|left, right| right.0.beam.total_cmp(&left.0.beam));
        surges.extend(
            movers
                .iter()
                .flat_map(|(_, trail)| trail.surges.iter().copied()),
        );
        surges.sort_by(|left, right| (right.gain * right.beam).total_cmp(&(left.gain * left.beam)));
        surges.truncate(MAX_WAKE_SURGES);
    }

    let mut first = 0usize;
    let mut movers_packed = 0usize;
    for (rig, trail) in ranked.into_iter().take(MAX_WAKES) {
        let count = trail.copy_into(first, now, rig.lifetime, &mut set);
        if count == 0 {
            continue;
        }
        let tail = set.nodes[first + count - 1].arc;
        set.heads[movers_packed] = WakeHead {
            first: first as u32,
            count: count as u32,
            beam: rig.beam,
            length: rig.length,
            lifetime: rig.lifetime,
            arm_slope: rig.arm_slope,
            width: rig.width,
            chop: rig.chop,
            gain: rig.gain,
            full_speed: rig.full_speed,
            reach: tail + rig.length + rig.beam + WAKE_MARGIN,
            ..default()
        };
        first += count;
        movers_packed += 1;
    }

    set.surge_count = surges.len() as u32;
    for (slot, surge) in surges.into_iter().enumerate() {
        set.surges[slot] = surge;
    }

    field.set = set;
    field.movers = movers_packed;
}

fn rig_hull(trigger: On<Add<Boat>>, mut commands: Commands) {
    commands.entity(trigger.entity).insert((
        WakeStraddle,
        WakeRig::hull(HULL_BEAM, HULL_LENGTH, HULL_FULL_SPEED),
        WakeMotion::default(),
        WakeTrail::default(),
    ));
}

fn steer_hulls(
    fleet: Option<Res<BoatFleet>>,
    mut hulls: Query<(&Boat, &mut WakeMotion, &mut WakeTrail), With<Boat>>,
) {
    let Some(fleet) = fleet else {
        return;
    };
    for (boat, mut motion, mut trail) in &mut hulls {
        if !fleet.enabled {
            trail.clear();
            continue;
        }
        let (side_x, side_z) = boat.heading.sin_cos();
        motion.position = boat.position;
        motion.heading = Vec2::new(side_x, side_z);
        motion.speed = fleet.speed;
    }
}

pub fn publish_wakes(
    field: Res<WakeField>,
    surface: Option<Res<WaterSurface>>,
    materials: Option<ResMut<Assets<WaterMaterial>>>,
) {
    let (Some(surface), Some(mut materials)) = (surface, materials) else {
        return;
    };
    for handle in surface.all() {
        let Some(mut material) = materials.get_mut(handle) else {
            continue;
        };
        material.extension.wakes = field.set;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::time::TimeUpdateStrategy;

    use crate::render::WaterMaterialExt;

    fn rig() -> WakeRig {
        WakeRig::hull(3.4, 14.0, 6.0)
    }

    fn swimmer() -> WakeRig {
        WakeRig {
            spacing: 1.0,
            full_speed: 2.0,
            gain: 0.4,
            ..WakeRig::hull(0.7, 1.8, 2.0)
        }
    }

    fn app_with(rig: WakeRig) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .add_systems(Update, (advance_trails, pack_wakes).chain());
        app.world_mut().spawn((
            rig,
            WakeMotion {
                heading: Vec2::Y,
                speed: 6.0,
                ..default()
            },
            WakeTrail::default(),
        ));
        app
    }

    fn sail(app: &mut App, x: f32, z: f32) {
        let world = app.world_mut();
        for mut motion in world.query::<&mut WakeMotion>().iter_mut(world) {
            motion.position = Vec2::new(x, z);
            motion.heading = Vec2::Y;
            motion.speed = 6.0;
        }
        app.update();
    }

    fn trail_of(app: &mut App) -> Vec<WakeNode> {
        app.world_mut()
            .query::<&WakeTrail>()
            .iter(app.world())
            .next()
            .map(|trail| trail.nodes.iter().copied().collect())
            .unwrap_or_default()
    }

    fn set_of(app: &App) -> WakeSet {
        app.world().resource::<WakeField>().set
    }

    fn movers_of(app: &App) -> usize {
        app.world().resource::<WakeField>().movers
    }

    fn walked(legs: &[(Vec2, usize)]) -> WakeTrail {
        let paced: Vec<(Vec2, usize, f32)> = legs
            .iter()
            .map(|(dir, count)| (*dir, *count, 6.0))
            .collect();
        walked_at(&paced)
    }

    fn walked_at(legs: &[(Vec2, usize, f32)]) -> WakeTrail {
        let mut nodes = Vec::new();
        let mut arc = 0.0;
        let mut origin = Vec2::ZERO;
        for (dir, count, speed) in legs {
            for step in 0..*count {
                nodes.push(WakeNode {
                    position: origin - *dir * (step as f32 * 4.0),
                    tangent: *dir,
                    birth: -(arc / 6.0),
                    speed: *speed,
                    arc,
                    beam: 3.4,
                });
                arc += 4.0;
            }
            origin -= *dir * (4.0 * *count as f32);
        }
        WakeTrail {
            nodes: nodes.into(),
            last: None,
            ..default()
        }
    }

    #[test]
    fn a_new_ship_is_rigged_for_a_wake() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins).add_observer(rig_hull);
        let ship = app.world_mut().spawn(Boat::default()).id();
        app.update();

        assert!(app.world().get::<WakeRig>(ship).is_some());
        assert!(app.world().get::<WakeTrail>(ship).is_some());
    }

    #[test]
    fn the_ship_tells_the_trail_which_way_the_bow_points() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(BoatFleet {
                enabled: true,
                speed: 6.0,
            })
            .add_observer(rig_hull)
            .add_systems(Update, steer_hulls);
        app.world_mut().spawn(Boat {
            position: Vec2::ZERO,
            heading: 0.0,
            ..default()
        });
        app.update();

        let motion = *app
            .world_mut()
            .query::<&WakeMotion>()
            .iter(app.world())
            .next()
            .unwrap();
        assert_eq!(motion.heading, Vec2::Y, "heading zero is due north");
        assert_eq!(motion.speed, 6.0);
    }

    #[test]
    fn a_moored_ship_drops_its_wake() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .insert_resource(BoatFleet {
                enabled: true,
                speed: 6.0,
            })
            .add_observer(rig_hull)
            .add_systems(Update, (steer_hulls, advance_trails, pack_wakes).chain());
        app.world_mut().spawn(Boat {
            position: Vec2::ZERO,
            heading: 0.0,
            ..default()
        });
        for step in 1..=6 {
            for mut boat in app
                .world_mut()
                .query::<&mut Boat>()
                .iter_mut(app.world_mut())
            {
                boat.position = Vec2::new(step as f32 * 4.0, 0.0);
            }
            app.update();
        }
        assert!(app.world().resource::<WakeField>().movers == 1);

        app.world_mut().resource_mut::<BoatFleet>().enabled = false;
        app.update();
        assert_eq!(app.world().resource::<WakeField>().movers, 0);
    }

    #[test]
    fn the_packed_uniform_reaches_the_water_material() {
        let mut app = App::new();
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial::default());
        app.add_plugins(MinimalPlugins)
            .add_plugins(WakeCorePlugin)
            .insert_resource(materials)
            .insert_resource(WaterSurface {
                material: handle.clone(),
                ring_materials: vec![],
            })
            .insert_resource(BoatFleet {
                enabled: true,
                speed: 6.0,
            });
        app.world_mut().spawn(Boat::default());
        for step in 1..=6 {
            for mut boat in app
                .world_mut()
                .query::<&mut Boat>()
                .iter_mut(app.world_mut())
            {
                boat.position = Vec2::new(step as f32 * 4.0, 0.0);
            }
            app.update();
        }

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert_eq!(
            material.extension.wakes,
            app.world().resource::<WakeField>().set
        );
        assert!(material.extension.wakes.heads[0].count > 1);
    }

    #[test]
    fn an_empty_field_clears_the_material_of_wakes() {
        let mut app = App::new();
        let mut materials = Assets::<WaterMaterial>::default();
        let handle = materials.add(WaterMaterial {
            extension: WaterMaterialExt {
                wakes: WakeSet::default(),
                ..default()
            },
            ..default()
        });
        app.add_plugins(MinimalPlugins)
            .insert_resource(materials)
            .insert_resource(WaterSurface {
                material: handle.clone(),
                ring_materials: vec![],
            })
            .init_resource::<WakeField>()
            .add_systems(Update, publish_wakes);
        app.update();

        let material = app
            .world()
            .resource::<Assets<WaterMaterial>>()
            .get(&handle)
            .unwrap();
        assert!(
            material
                .extension
                .wakes
                .heads
                .iter()
                .all(|head| head.count == 0)
        );
    }

    #[test]
    fn a_corner_keeps_one_continuous_arc() {
        let trail = walked(&[(Vec2::X, 6), (Vec2::Y, 6)]);
        let nodes: Vec<WakeNode> = trail.nodes.iter().copied().collect();
        for pair in nodes.windows(2) {
            assert!(
                pair[1].arc > pair[0].arc,
                "the arc keeps counting across the corner instead of restarting"
            );
        }
        assert_eq!(nodes.last().unwrap().arc, 44.0);
    }

    #[test]
    fn a_corner_bends_the_frame_without_flipping_it() {
        let trail = walked(&[(Vec2::X, 6), (Vec2::Y, 6)]);
        let nodes: Vec<WakeNode> = trail.nodes.iter().copied().collect();
        assert_eq!(
            nodes[0].tangent,
            Vec2::X,
            "the newest node runs along its leg"
        );
        assert_eq!(
            nodes[nodes.len() - 1].tangent,
            Vec2::Y,
            "the oldest node keeps the leg it was laid on"
        );
        for pair in nodes.windows(2) {
            assert!(
                pair[0].tangent.dot(pair[1].tangent) >= 0.0,
                "the frame may turn at a corner but must never jump more than a right angle"
            );
        }
    }

    #[test]
    fn a_stopped_mover_keeps_the_speed_of_its_older_nodes() {
        let trail = walked_at(&[(Vec2::X, 6, 0.0), (Vec2::Y, 6, 6.0)]);
        let nodes: Vec<WakeNode> = trail.nodes.iter().copied().collect();
        assert_eq!(
            nodes[0].speed, 0.0,
            "the newest node knows the mover stopped"
        );
        assert!(
            nodes[nodes.len() - 1].speed > 0.0,
            "an older node must keep the speed it was laid at, not the current one"
        );
    }

    #[test]
    fn the_packed_head_carries_the_whole_trail() {
        let mut app = app_with(rig());
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }

        let set = set_of(&app);
        let head = set.heads[0];
        let nodes = trail_of(&mut app);
        assert_eq!(head.count as usize, nodes.len());
        for (offset, node) in nodes.iter().enumerate() {
            assert_eq!(
                set.nodes[head.first as usize + offset].position,
                node.position
            );
        }
    }

    #[test]
    fn the_packed_head_drops_the_nodes_that_have_faded() {
        let fading = WakeRig {
            spacing: 1.0,
            lifetime: 3.0,
            ..rig()
        };
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(0.25),
            ))
            .add_systems(Update, (advance_trails, pack_wakes).chain());
        app.world_mut().spawn((
            fading,
            WakeMotion {
                heading: Vec2::Y,
                speed: 6.0,
                ..default()
            },
            WakeTrail::default(),
        ));
        for step in 1..=20 {
            sail(&mut app, 0.0, step as f32 * 1.5);
        }

        let nodes = trail_of(&mut app);
        let set = set_of(&app);
        let head = set.heads[0];
        let live = nodes
            .iter()
            .filter(|node| set.time - node.birth < fading.lifetime)
            .count();
        assert!(
            nodes.len() > live,
            "the mover keeps sailing, so the history outlives its own wake: {} nodes, {} live",
            nodes.len(),
            live
        );
        assert_eq!(
            head.count as usize, live,
            "only the trail that can still show is packed"
        );
        for offset in 0..head.count as usize {
            assert_eq!(
                set.nodes[head.first as usize + offset].position,
                nodes[offset].position,
                "the packed nodes are the newest ones"
            );
        }
        assert!(
            head.reach
                < nodes[nodes.len() - 1].arc + fading.length + fading.beam + WAKE_MARGIN,
            "the reach bounds the live trail, not the faded one behind it"
        );
    }

    #[test]
    fn the_first_frame_anchors_the_hull() {
        let mut app = app_with(rig());
        app.update();

        let nodes = trail_of(&mut app);
        assert_eq!(nodes.len(), 1, "the mover plants one node where it sits");
        assert_eq!(nodes[0].position, Vec2::ZERO);
        assert_eq!(nodes[0].arc, 0.0);
        assert_eq!(
            nodes[0].tangent,
            Vec2::Y,
            "the anchor knows which way it faces"
        );
    }

    #[test]
    fn a_short_shuffle_leaves_the_anchor_alone() {
        let mut app = app_with(rig());
        app.update();

        sail(&mut app, 0.0, 1.0);
        let nodes = trail_of(&mut app);
        assert_eq!(
            nodes.len(),
            1,
            "a shuffle shorter than a stride is not a wake"
        );
        assert_eq!(nodes[0].position, Vec2::new(0.0, 1.0));
    }

    #[test]
    fn every_stride_drops_a_node() {
        let mut app = app_with(rig());
        app.update();

        sail(&mut app, 0.0, 4.0);
        sail(&mut app, 0.0, 8.0);
        let nodes = trail_of(&mut app);
        assert_eq!(nodes.len(), 3, "the newest node rides with the mover");
        assert_eq!(nodes[0].position, Vec2::new(0.0, 8.0));
        assert_eq!(nodes[2].position, Vec2::ZERO);
    }

    #[test]
    fn a_smooth_creep_still_lays_a_trail() {
        let mut app = app_with(rig());
        app.update();

        for step in 1..=10 {
            sail(&mut app, step as f32 * 0.5, 0.0);
        }
        let nodes = trail_of(&mut app);
        assert!(
            nodes.len() >= 2,
            "a mover that glides in sub-stride steps must still drop stride nodes, not freeze the trail: {}",
            nodes.len()
        );
    }

    #[test]
    fn the_trail_counts_the_distance_it_travelled() {
        let mut app = app_with(rig());
        app.update();

        sail(&mut app, 0.0, 4.0);
        sail(&mut app, 4.0, 4.0);
        let nodes = trail_of(&mut app);
        assert_eq!(nodes[0].arc, 0.0, "the bow is the zero of the trail");
        assert_eq!(nodes[1].arc, 4.0);
        assert_eq!(
            nodes[2].arc, 8.0,
            "the arc follows the corner the mover turned"
        );
    }

    #[test]
    fn the_wake_runs_along_the_path_not_a_stale_heading() {
        let mut app = app_with(rig());
        app.update();

        sail(&mut app, 4.0, 0.0);
        let nodes = trail_of(&mut app);
        assert_eq!(nodes[0].position, Vec2::new(4.0, 0.0));
        assert_eq!(
            nodes[0].tangent,
            Vec2::X,
            "a mover that slides east leaves an east-running wake, even while it still faces north"
        );
    }

    #[test]
    fn the_trail_stops_at_the_head_capacity() {
        let mut app = app_with(rig());
        app.update();

        for step in 1..=100 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }
        let nodes = trail_of(&mut app);
        assert_eq!(nodes.len(), MAX_WAKE_NODES_PER_HEAD);
        assert_eq!(nodes[0].position, Vec2::new(400.0, 0.0));
    }

    #[test]
    fn a_single_node_is_not_a_wake() {
        let mut app = app_with(rig());
        app.update();

        assert_eq!(movers_of(&app), 0, "nothing has been left behind yet");
        assert!(set_of(&app).heads.iter().all(|head| head.count == 0));
    }

    #[test]
    fn every_mover_gets_its_own_head_and_its_own_nodes() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .add_systems(Update, (advance_trails, pack_wakes));
        for x in [0.0, 40.0] {
            app.world_mut().spawn((
                rig(),
                WakeMotion {
                    position: Vec2::new(x, 0.0),
                    heading: Vec2::Y,
                    speed: 6.0,
                    breaks_surface: true,
                },
                WakeTrail::default(),
            ));
        }
        for step in 1..=6 {
            app.update();
            let world = app.world_mut();
            for (index, mut motion) in world.query::<&mut WakeMotion>().iter_mut(world).enumerate()
            {
                motion.position.y = (step + index) as f32 * 4.0;
            }
        }

        let field = app.world().resource::<WakeField>();
        assert_eq!(field.movers, 2);
        let first = field.set.heads[0];
        let second = field.set.heads[1];
        assert!(first.count >= 2 && second.count >= 2);
        assert_eq!(first.first, 0);
        assert!(
            second.first >= first.first + first.count,
            "the heads must not share nodes"
        );
        assert!(
            (second.first + second.count) as usize <= MAX_WAKE_NODES,
            "the pool holds every node the heads point at"
        );
    }

    #[test]
    fn the_larger_hull_is_packed_first() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .add_systems(Update, (advance_trails, pack_wakes));
        for (index, hull) in [swimmer(), rig()].into_iter().enumerate() {
            app.world_mut().spawn((
                hull,
                WakeMotion {
                    position: Vec2::new(index as f32 * 40.0, 0.0),
                    heading: Vec2::Y,
                    speed: 6.0,
                    breaks_surface: true,
                },
                WakeTrail::default(),
            ));
        }
        for step in 1..=6 {
            app.update();
            let world = app.world_mut();
            for mut motion in world.query::<&mut WakeMotion>().iter_mut(world) {
                motion.position.y = step as f32 * 4.0;
            }
        }

        let field = app.world().resource::<WakeField>();
        assert_eq!(field.movers, 2);
        assert!(
            field.set.heads[0].beam > field.set.heads[1].beam,
            "the ship keeps its whole trail before the swimmer gets its share"
        );
    }

    #[test]
    fn the_head_reach_covers_the_end_of_its_trail() {
        let mut app = app_with(rig());
        app.update();
        for step in 1..=20 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }

        let set = set_of(&app);
        let head = set.heads[0];
        let tail = set.nodes[(head.first + head.count - 1) as usize].arc;
        assert!(
            head.reach > tail,
            "a wake is invisible beyond the reach that bounds it"
        );
        assert!(
            (head.reach - tail - rig().length - rig().beam - WAKE_MARGIN).abs() < 1e-4,
            "the reach also bounds the bow arc ahead of the newest node"
        );
    }

    fn coast(app: &mut App, x: f32, z: f32) {
        let world = app.world_mut();
        for mut motion in world.query::<&mut WakeMotion>().iter_mut(world) {
            motion.position = Vec2::new(x, z);
            motion.heading = Vec2::Y;
            motion.speed = 0.0;
        }
        app.update();
    }

    fn surging_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                std::time::Duration::from_secs_f32(0.5),
            ))
            .add_systems(Update, (advance_trails, pack_wakes).chain());
        app.world_mut().spawn((
            rig(),
            WakeMotion {
                heading: Vec2::Y,
                speed: 6.0,
                ..default()
            },
            WakeTrail::default(),
        ));
        app
    }

    #[test]
    fn a_run_that_stops_sheds_a_surge_ahead() {
        let mut app = surging_app();
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }
        coast(&mut app, 24.0, 0.0);
        coast(&mut app, 24.0, 0.0);

        let set = set_of(&app);
        assert!(
            set.surge_count >= 1,
            "the bow surge detaches when the run ends"
        );
        let surge = set.surges[0];
        assert_eq!(surge.direction, Vec2::Y);
        assert!(
            surge.position.y > rig().length * 0.5,
            "the surge runs ahead of the stopped hull"
        );
        assert!(
            surge.speed < surge.initial_speed,
            "and starts slowing the moment it detaches"
        );
        assert!(
            surge.initial_speed > 5.0,
            "it leaves at the speed of the run, not the crawl"
        );
    }

    #[test]
    fn a_detached_surge_keeps_its_own_speed() {
        let mut app = surging_app();
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }
        coast(&mut app, 24.0, 0.0);

        let mut last_speed = f32::MAX;
        let mut last_ahead = 0.0;
        for _ in 0..6 {
            coast(&mut app, 24.0, 0.0);
            let surge = set_of(&app).surges[0];
            assert!(
                surge.speed <= last_speed,
                "a surge only ever gives its speed back to the water"
            );
            assert!(
                surge.position.y >= last_ahead,
                "and keeps running ahead of the hull it left"
            );
            last_speed = surge.speed;
            last_ahead = surge.position.y;
        }
    }

    #[test]
    fn a_surge_fades_out_after_its_run() {
        let mut app = surging_app();
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }
        for _ in 0..120 {
            coast(&mut app, 24.0, 0.0);
        }
        assert_eq!(
            set_of(&app).surge_count,
            0,
            "a spent surge leaves the uniform"
        );
    }

    #[test]
    fn a_mover_below_the_surface_sheds_no_surge() {
        let mut app = surging_app();
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }
        for _ in 0..4 {
            let world = app.world_mut();
            for mut motion in world.query::<&mut WakeMotion>().iter_mut(world) {
                motion.speed = 0.0;
                motion.breaks_surface = false;
            }
            app.update();
        }
        assert_eq!(
            set_of(&app).surge_count,
            0,
            "a hull under water pushes no bow surge"
        );
    }

    #[test]
    fn the_uniform_only_holds_as_many_heads_as_it_has() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .add_systems(Update, (advance_trails, pack_wakes));
        for index in 0..MAX_WAKES + 2 {
            app.world_mut().spawn((
                rig(),
                WakeMotion {
                    position: Vec2::new(index as f32 * 40.0, 0.0),
                    heading: Vec2::Y,
                    speed: 6.0,
                    breaks_surface: true,
                },
                WakeTrail::default(),
            ));
        }
        for step in 1..=6 {
            app.update();
            let world = app.world_mut();
            for mut motion in world.query::<&mut WakeMotion>().iter_mut(world) {
                motion.position.y = step as f32 * 4.0;
            }
        }

        assert_eq!(app.world().resource::<WakeField>().movers, MAX_WAKES);
    }

    #[test]
    fn the_pool_holds_a_full_trail_for_every_head() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<WakeField>()
            .add_systems(Update, (advance_trails, pack_wakes));
        for index in 0..MAX_WAKES {
            app.world_mut().spawn((
                rig(),
                WakeMotion {
                    position: Vec2::new(index as f32 * 40.0, 0.0),
                    heading: Vec2::Y,
                    speed: 6.0,
                    breaks_surface: true,
                },
                WakeTrail::default(),
            ));
        }
        for step in 1..=MAX_WAKE_NODES_PER_HEAD + 4 {
            let world = app.world_mut();
            for (index, mut motion) in world.query::<&mut WakeMotion>().iter_mut(world).enumerate()
            {
                motion.position.y = (step + index) as f32 * 4.0;
            }
            app.update();
        }

        let field = app.world().resource::<WakeField>();
        assert_eq!(field.movers, MAX_WAKES);
        for head in field.set.heads.iter() {
            assert_eq!(
                head.count as usize, MAX_WAKE_NODES_PER_HEAD,
                "no head may be starved while the pool has room for it"
            );
            assert!((head.first + head.count) as usize <= MAX_WAKE_NODES);
        }
        assert_eq!(
            MAX_WAKE_NODES,
            MAX_WAKES * MAX_WAKE_NODES_PER_HEAD,
            "the pool is sized for a full trail on every head"
        );
    }

    #[test]
    fn switching_the_wakes_off_blanks_the_uniform() {
        let mut app = app_with(rig());
        app.world_mut().resource_mut::<WakeField>().enabled = false;
        for step in 1..=6 {
            sail(&mut app, step as f32 * 4.0, 0.0);
        }

        assert_eq!(movers_of(&app), 0);
        assert!(set_of(&app).heads.iter().all(|head| head.count == 0));
    }
}
