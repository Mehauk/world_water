use bevy::prelude::*;
use bevy_shader_kit::math::{lerp, smoothstep};

use crate::render::{KELVIN_SLOPE, MAX_WAKE_NODES_PER_HEAD, WakeHead, WakeSet, WakeSurge};
use crate::simulation::wake::WAKE_MARGIN;

const WAKE_GRAVITY: f32 = 9.81;
const WAKE_ARM_BAND: f32 = 2.0;
const WAKE_CHANNEL: f32 = 2.5;
const WAKE_BOW_LIFT: f32 = 0.22;
const WAKE_STERN_LIFT: f32 = 0.16;
const WAKE_ROLLER_LIFT: f32 = 0.16;
const WAKE_ROLLER_K_FLOOR: f32 = 0.45;
const WAKE_DIVER_LIFT: f32 = 0.22;
const WAKE_MAX_K: f32 = 1.2;
const WAKE_WIDE_SLOPE: f32 = 3.0;
const WAKE_FAST_ARM: f32 = 0.65;
const WAKE_RUN_BOOST: f32 = 0.35;
const WAKE_RUN_REF: f32 = 0.65;
const WAKE_ARMS_CALM: f32 = 0.08;
const WAKE_ARMS_RUN: f32 = 4.3;
const WAKE_ARC_WIDTH: f32 = 0.4;
const WAKE_ARC_REACH: f32 = 2.0;
const WAKE_JOIN_BLEND: f32 = 2.0;
const SURGE_REACH: f32 = 14.0;
const SURGE_ARC_REACH: f32 = 6.0;
const SURGE_LIFT: f32 = 0.24;
const SURGE_WIDTH: f32 = 0.4;
const SURGE_SPREAD: f32 = 0.3;

const UNBOUNDED: f32 = 1.0e10;
const UNFOUND: f32 = 1.0e5;

fn wake_unit(dir: Vec2) -> Vec2 {
    let long = dir.length();
    if long < 1.0e-4 {
        return Vec2::Y;
    }
    dir / long
}

fn wake_perp(dir: Vec2) -> Vec2 {
    Vec2::new(-dir.y, dir.x)
}

fn wake_arm_slope(speed: f32, length: f32, kelvin: f32) -> f32 {
    let froude = speed / (WAKE_GRAVITY * length.max(0.5)).sqrt();
    let narrow = kelvin.max(0.05) * WAKE_FAST_ARM;
    lerp(
        WAKE_WIDE_SLOPE,
        narrow,
        smoothstep(WAKE_ARMS_CALM, WAKE_ARMS_RUN, froude),
    )
}

fn arc_height(behind: f32, side: f32, beam: f32, arm: f32, width: f32, reach: f32) -> f32 {
    let core = beam * 0.6;
    let ridge =
        -beam * 0.5 + ((side * side + core * core).sqrt() - core) / arm.max(0.05);
    let d = (behind - ridge) / width;
    let bell = (-d * d).exp();
    let span = (-(behind * behind + side * side) / (reach * reach)).exp();
    bell * span
}

fn roller_height(width: f32, along: f32, side: f32, k: f32) -> f32 {
    let off = side / width;
    (-(off * off)).exp() * (along * k).cos()
}

fn arm_band_height(width: f32, wedge: f32, arm: f32, along: f32, side: f32, k: f32) -> f32 {
    let edge = (side.abs() - wedge) / width;
    let bell = (-edge * edge).exp();
    let spread = (arm * 1.4).max(0.1);
    let k2 = (k * 2.5).min(1.6);
    bell * ((along - side.abs() / spread) * k2).cos()
}

struct Nearest {
    distance: f32,
    along: f32,
    side: f32,
    age: f32,
    pace: f32,
}

impl Nearest {
    fn unfound(pace: f32) -> Self {
        Self {
            distance: UNBOUNDED,
            along: 0.0,
            side: UNFOUND,
            age: UNFOUND,
            pace,
        }
    }
}

fn closest_tracks(set: &WakeSet, head: &WakeHead, at: Vec2, pace: f32) -> (Nearest, Nearest) {
    let mut best = Nearest::unfound(pace);
    let mut second = Nearest::unfound(pace);
    let last = head.first + head.count.min(MAX_WAKE_NODES_PER_HEAD as u32) - 1;
    for index in head.first..last {
        let (Some(node), Some(next)) = (
            set.nodes.get(index as usize),
            set.nodes.get(index as usize + 1),
        ) else {
            break;
        };
        let span = next.position - node.position;
        let near = at - node.position;
        let t = (near.dot(span) / span.dot(span).max(1.0e-4)).clamp(0.0, 1.0);
        let offset = near - span * t;
        let heading = wake_unit(Vec2::lerp(node.tangent, next.tangent, t));
        let found = Nearest {
            distance: offset.dot(offset),
            along: lerp(node.arc, next.arc, t),
            side: offset.dot(wake_perp(heading)),
            age: lerp(set.time - node.birth, set.time - next.birth, t),
            pace: lerp(node.speed, next.speed, t).max(0.1),
        };
        if found.distance < best.distance {
            second = best;
            best = found;
        } else if found.distance < second.distance {
            second = found;
        }
    }
    (best, second)
}

fn head_height(head: &WakeHead, set: &WakeSet, at: Vec2) -> f32 {
    if head.count < 2 || head.beam <= 0.0 || head.lifetime <= 0.0 {
        return 0.0;
    }
    let Some(stem) = set.nodes.get(head.first as usize) else {
        return 0.0;
    };
    let off = at - stem.position;
    if head.reach > 0.0 && off.dot(off) > head.reach * head.reach {
        return 0.0;
    }

    let beam = head.beam;
    let stem_dir = wake_unit(stem.tangent);
    let stem_pace = stem.speed.max(0.1);
    let stem_drive = (stem.speed / head.full_speed.max(0.1)).clamp(0.0, 1.0);
    let stem_glow = head.gain
        * stem_drive
        * (1.0 + WAKE_RUN_BOOST * stem_drive)
        * (1.0 - (set.time - stem.birth) / head.lifetime).max(0.0);

    let stem_arm = wake_arm_slope(stem_pace, head.length, head.arm_slope);
    let ahead = off.dot(stem_dir);
    let athwart = off.dot(wake_perp(stem_dir));
    let arc_reach = head.length * 0.5 + beam * WAKE_ARC_REACH;
    let arc_width = beam * WAKE_ARC_WIDTH;
    let bow = arc_height(
        head.length * 0.5 - ahead,
        athwart,
        beam,
        stem_arm,
        arc_width,
        arc_reach,
    );
    let stern = arc_height(
        -head.length * 0.5 - ahead,
        athwart,
        beam,
        stem_arm,
        arc_width,
        arc_reach,
    );
    let mut height = stem_glow * (WAKE_BOW_LIFT * bow + WAKE_STERN_LIFT * stern);

    let (best, second) = closest_tracks(set, head, at, stem_pace);
    let blend = 0.5
        + 0.5 * smoothstep(
            0.0,
            WAKE_JOIN_BLEND,
            second.distance.sqrt() - best.distance.sqrt(),
        );
    let along = lerp(second.along, best.along, blend);
    let side = lerp(second.side, best.side, blend);
    let age = lerp(second.age, best.age, blend);
    let pace = lerp(second.pace, best.pace, blend);

    let arm = wake_arm_slope(pace, head.length, head.arm_slope);
    let reach = beam * 0.5 + arm * along + WAKE_MARGIN;
    let edge = 1.0 - smoothstep(0.65, 1.0, best.distance.min(reach * reach).sqrt() / reach);
    let fade = (1.0 - age / head.lifetime).max(0.0);
    let stern_at = head.length * 0.5;
    let sternward = smoothstep(stern_at - beam * 0.35, stern_at + beam * 0.5, along);
    let trail_along = (along - stern_at).max(0.0);
    let drive = (pace / (head.full_speed * WAKE_RUN_REF).max(0.1)).clamp(0.0, 3.0);
    let run = 1.0 + WAKE_RUN_BOOST * drive;
    let k = (WAKE_GRAVITY / pace.powi(2).max(0.25)).min(WAKE_MAX_K);
    let glow = head.gain * drive * run * fade * sternward;
    let swell = glow * fade;

    if swell > 0.0 && best.distance < reach * reach {
        let channel = (beam * 0.5 + arm * trail_along).min(beam * WAKE_CHANNEL);
        height += swell
            * edge
            * WAKE_ROLLER_LIFT
            * roller_height(channel, trail_along, side, k.max(WAKE_ROLLER_K_FLOOR));

        let wedge = beam * 0.5 + arm * trail_along;
        let arm_glow = glow * head.chop * WAKE_DIVER_LIFT * edge;
        height += arm_glow
            * arm_band_height(
                WAKE_ARM_BAND,
                wedge,
                arm,
                trail_along,
                side,
                (k * 3.0).min(WAKE_MAX_K),
            );
    }
    height
}

fn surge_height(surge: &WakeSurge, at: Vec2) -> f32 {
    if surge.lifetime <= 0.0 || surge.gain <= 0.0 {
        return 0.0;
    }
    let off = at - surge.position;
    let reach = surge.beam * SURGE_REACH;
    if off.dot(off) > reach * reach {
        return 0.0;
    }
    let dir = wake_unit(surge.direction);
    let behind = -off.dot(dir);
    let side = off.dot(wake_perp(dir));
    let fade = (1.0 - surge.age / surge.lifetime).max(0.0);
    let drive = (surge.speed / surge.initial_speed.max(0.1)).clamp(0.0, 1.0);
    let arm = wake_arm_slope(surge.speed, surge.length, KELVIN_SLOPE);
    let width = surge.beam * (SURGE_WIDTH + SURGE_SPREAD * surge.age);
    arc_height(behind, side, surge.beam, arm, width, surge.beam * SURGE_ARC_REACH)
        * surge.gain
        * fade
        * drive
        * SURGE_LIFT
}

pub fn wake_height_at(set: &WakeSet, at: Vec2) -> f32 {
    let mut total = 0.0;
    for head in set.heads.iter() {
        total += head_height(head, set, at);
    }
    for surge in set.surges.iter().take(set.surge_count as usize) {
        total += surge_height(surge, at);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::WakeNode;

    fn trail_running_north(steps: usize) -> WakeSet {
        let mut set = WakeSet {
            time: 10.0,
            ..default()
        };
        for index in 0..steps {
            set.nodes[index] = WakeNode {
                position: Vec2::new(0.0, -(index as f32 * 4.0)),
                tangent: Vec2::Y,
                birth: 10.0 - index as f32 * 0.7,
                speed: 6.0,
                arc: index as f32 * 4.0,
                beam: 3.4,
            };
        }
        let head = WakeHead {
            first: 0,
            count: steps as u32,
            beam: 3.4,
            length: 14.0,
            lifetime: 25.0,
            arm_slope: KELVIN_SLOPE,
            width: 1.0,
            chop: 0.8,
            gain: 0.85,
            full_speed: 6.0,
            reach: steps as f32 * 4.0 + 30.0,
            ..default()
        };
        set.heads[0] = head;
        set
    }

    #[test]
    fn an_empty_uniform_lifts_nothing() {
        let set = WakeSet::default();
        for at in [Vec2::ZERO, Vec2::new(40.0, -12.0), Vec2::new(-3.0, 3.0)] {
            assert_eq!(wake_height_at(&set, at), 0.0);
        }
    }

    #[test]
    fn a_run_lifts_water_along_its_trail() {
        let set = trail_running_north(12);
        let beside = wake_height_at(&set, Vec2::new(0.0, -20.0));
        let clear = wake_height_at(&set, Vec2::new(90.0, -20.0));
        assert!(
            beside.abs() > 0.01,
            "the trail must move the water the shader moves: {beside}"
        );
        assert_eq!(clear, 0.0, "nothing beyond the reach may be lifted");
    }

    #[test]
    fn the_wake_is_symmetric_across_the_trail() {
        let set = trail_running_north(12);
        let port = wake_height_at(&set, Vec2::new(-2.6, -20.0));
        let starboard = wake_height_at(&set, Vec2::new(2.6, -20.0));
        assert!(port.abs() > 0.01, "the trail must move the water: {port}");
        assert!(
            (port - starboard).abs() < 1.0e-6,
            "a hull drives a mirror-symmetric wake: {port} {starboard}"
        );
    }

    #[test]
    fn the_trail_rolls_along_its_own_length() {
        let set = trail_running_north(12);
        let near = wake_height_at(&set, Vec2::new(0.0, -20.0));
        let far = wake_height_at(&set, Vec2::new(0.0, -27.0));
        assert!(
            near * far < 0.0,
            "half a wavelength down the trail the rollers must lean the other way: {near} {far}"
        );
    }

    #[test]
    fn a_surge_lifts_water_ahead_of_the_hull() {
        let mut set = trail_running_north(12);
        set.surge_count = 1;
        set.surges[0] = WakeSurge {
            position: Vec2::new(0.0, 30.0),
            direction: Vec2::Y,
            speed: 5.0,
            initial_speed: 6.0,
            age: 1.0,
            lifetime: 8.0,
            beam: 3.4,
            length: 14.0,
            gain: 0.85,
            full_speed: 6.0,
            ..default()
        };
        let crest = wake_height_at(&set, Vec2::new(0.0, 31.7));
        assert!(
            crest > 0.05,
            "the detached bow wave must rise ahead of its centre: {crest}"
        );
        assert!(
            wake_height_at(&set, Vec2::new(0.0, 90.0)) < crest,
            "and it must be bounded"
        );
    }

    #[test]
    fn a_spent_surge_is_gone() {
        let mut set = trail_running_north(4);
        set.surge_count = 1;
        set.surges[0] = WakeSurge {
            position: Vec2::new(0.0, 30.0),
            direction: Vec2::Y,
            speed: 5.0,
            initial_speed: 6.0,
            age: 9.0,
            lifetime: 8.0,
            beam: 3.4,
            length: 14.0,
            gain: 0.85,
            full_speed: 6.0,
            ..default()
        };
        assert_eq!(wake_height_at(&set, Vec2::new(0.0, 26.0)), 0.0);
    }

    #[test]
    fn a_single_node_is_not_a_wake() {
        let set = trail_running_north(1);
        assert_eq!(wake_height_at(&set, Vec2::new(0.0, -4.0)), 0.0);
    }

    fn shader_constant(source: &str, name: &str) -> f32 {
        let marker = format!("const {name}: f32 = ");
        let at = source
            .find(&marker)
            .unwrap_or_else(|| panic!("wake.wesl declares no {name}"));
        let rest = &source[at + marker.len()..];
        let end = rest.find(';').expect("a constant ends with a semicolon");
        rest[..end].trim().parse().expect("a constant is a number")
    }

    #[test]
    fn the_cpu_mirror_keeps_the_shader_constants() {
        let source = include_str!("../shaders/water/wake.wesl");
        let shared = [
            ("WAKE_GRAVITY", WAKE_GRAVITY),
            ("WAKE_MARGIN", WAKE_MARGIN),
            ("WAKE_ARM_BAND", WAKE_ARM_BAND),
            ("WAKE_CHANNEL", WAKE_CHANNEL),
            ("WAKE_BOW_LIFT", WAKE_BOW_LIFT),
            ("WAKE_STERN_LIFT", WAKE_STERN_LIFT),
            ("WAKE_ROLLER_LIFT", WAKE_ROLLER_LIFT),
            ("WAKE_ROLLER_K_FLOOR", WAKE_ROLLER_K_FLOOR),
            ("WAKE_DIVER_LIFT", WAKE_DIVER_LIFT),
            ("WAKE_MAX_K", WAKE_MAX_K),
            ("WAKE_KELVIN_SLOPE", KELVIN_SLOPE),
            ("WAKE_WIDE_SLOPE", WAKE_WIDE_SLOPE),
            ("WAKE_FAST_ARM", WAKE_FAST_ARM),
            ("WAKE_RUN_BOOST", WAKE_RUN_BOOST),
            ("WAKE_RUN_REF", WAKE_RUN_REF),
            ("WAKE_ARMS_CALM", WAKE_ARMS_CALM),
            ("WAKE_ARMS_RUN", WAKE_ARMS_RUN),
            ("WAKE_ARC_WIDTH", WAKE_ARC_WIDTH),
            ("WAKE_ARC_REACH", WAKE_ARC_REACH),
            ("WAKE_JOIN_BLEND", WAKE_JOIN_BLEND),
            ("SURGE_REACH", SURGE_REACH),
            ("SURGE_ARC_REACH", SURGE_ARC_REACH),
            ("SURGE_LIFT", SURGE_LIFT),
            ("SURGE_WIDTH", SURGE_WIDTH),
            ("SURGE_SPREAD", SURGE_SPREAD),
        ];
        for (name, value) in shared {
            assert_eq!(
                shader_constant(source, name),
                value,
                "{name} drifted between wake.wesl and the cpu mirror"
            );
        }
    }
}
