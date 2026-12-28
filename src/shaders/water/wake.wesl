import bevy_shader_kit::shaders::noise::cellular2d::cellular_seams_2d;
import bevy_shader_kit::shaders::noise::fbm2d::scrolling_fbm_2d;

struct WakeNode {
    position: vec2<f32>,
    tangent: vec2<f32>,
    birth: f32,
    speed: f32,
    arc: f32,
    beam: f32,
}

struct WakeHead {
    first: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
    beam: f32,
    length: f32,
    lifetime: f32,
    arm_slope: f32,
    width: f32,
    chop: f32,
    gain: f32,
    full_speed: f32,
    reach: f32,
    pad2: f32,
    pad3: f32,
    pad4: f32,
}

struct WakeSurge {
    position: vec2<f32>,
    direction: vec2<f32>,
    speed: f32,
    initial_speed: f32,
    age: f32,
    lifetime: f32,
    beam: f32,
    length: f32,
    gain: f32,
    full_speed: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}

struct WakeSet {
    time: f32,
    surge_count: u32,
    pad1: f32,
    pad2: f32,
    heads: array<WakeHead, 4>,
    nodes: array<WakeNode, 192>,
    surges: array<WakeSurge, 12>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(119)
var<uniform> wakes: WakeSet;

const WAKE_GRAVITY: f32 = 9.81;
const WAKE_MARGIN: f32 = 8.0;
const WAKE_ARM_BAND: f32 = 2.0;
const WAKE_ARM_FOAM: f32 = 4.0;
const WAKE_ARM_FOAM_GAIN: f32 = 1.7;
const WAKE_FOAM_GAIN: f32 = 1.1;
const WAKE_WEB_SCALE: vec2<f32> = vec2<f32>(0.9, 1.7);
const WAKE_WEB_SEAM: f32 = 0.5;
const WAKE_WEB_DRIFT: f32 = 0.35;
const WAKE_CHANNEL: f32 = 2.5;
const WAKE_BOW_LIFT: f32 = 0.22;
const WAKE_BOW_FOAM: f32 = 0.55;
const WAKE_STERN_LIFT: f32 = 0.16;
const WAKE_ROLLER_LIFT: f32 = 0.16;
const WAKE_ROLLER_DECAY: f32 = 0.06;
const WAKE_ROLLER_K_FLOOR: f32 = 0.45;
const WAKE_CHURN_STEP: f32 = 0.15;
const WAKE_CHURN_FOAM: f32 = 0.5;
const WAKE_STEM_DECAY: f32 = 0.045;
const WAKE_DIVER_LIFT: f32 = 0.22;
const WAKE_CHURN_SLOPE: f32 = 0.25;
const WAKE_HEADS: u32 = 4u;
const WAKE_NODES_PER_HEAD: u32 = 48u;
const WAKE_MAX_K: f32 = 1.2;
const WAKE_KELVIN_SLOPE: f32 = 0.3541;
const WAKE_WIDE_SLOPE: f32 = 3.0;
const WAKE_FAST_ARM: f32 = 0.65;
const WAKE_RUN_BOOST: f32 = 0.35;
const WAKE_RUN_REF: f32 = 0.65;
const WAKE_ARMS_CALM: f32 = 0.08;
const WAKE_ARMS_RUN: f32 = 4.3;
const WAKE_ARC_WIDTH: f32 = 0.4;
const WAKE_ARC_REACH: f32 = 2.0;
const WAKE_SURGES: u32 = 12u;
const SURGE_REACH: f32 = 14.0;
const SURGE_ARC_REACH: f32 = 6.0;
const SURGE_LIFT: f32 = 0.24;
const SURGE_FOAM: f32 = 0.8;
const SURGE_WIDTH: f32 = 0.4;
const SURGE_SPREAD: f32 = 0.3;
const WAKE_JOIN_BLEND: f32 = 2.0;

fn wake_perp(dir: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-dir.y, dir.x);
}

fn wake_unit(dir: vec2<f32>) -> vec2<f32> {
    let long = length(dir);
    if (long < 1.0e-4) {
        return vec2<f32>(0.0, 1.0);
    }
    return dir / long;
}

fn wake_arm_slope(speed: f32, length: f32, kelvin: f32) -> f32 {
    let froude = speed / sqrt(WAKE_GRAVITY * max(length, 0.5));
    return mix(WAKE_WIDE_SLOPE, max(kelvin, 0.05) * WAKE_FAST_ARM, smoothstep(WAKE_ARMS_CALM, WAKE_ARMS_RUN, froude));
}

fn wake_arc(behind: f32, side: f32, beam: f32, arm: f32, width: f32, reach: f32) -> vec3<f32> {
    let core = beam * 0.6;
    let ridge = -beam * 0.5 + (sqrt(side * side + core * core) - core) / max(arm, 0.05);
    let d = (behind - ridge) / width;
    let bell = exp(-d * d);
    let spread = side / (max(arm, 0.05) * sqrt(side * side + core * core));
    let span = exp(-(behind * behind + side * side) / (reach * reach));
    let db = -2.0 * d / width * bell;
    let along = span * (db - bell * 2.0 * behind / (reach * reach));
    let across = span * (-db * spread - bell * 2.0 * side / (reach * reach));
    return vec3<f32>(bell * span, along, across);
}

fn wake_roller(width: f32, along: f32, side: f32, k: f32) -> vec3<f32> {
    let bell = exp(-(side / width) * (side / width));
    return vec3<f32>(
        bell * cos(along * k),
        -bell * k * sin(along * k),
        bell * (-2.0 * side / (width * width)) * cos(along * k),
    );
}

fn wake_arm_band(width: f32, wedge: f32, arm: f32, along: f32, side: f32, k: f32) -> vec3<f32> {
    var sign = 1.0;
    if (side < 0.0) {
        sign = -1.0;
    }
    let edge = (abs(side) - wedge) / width;
    let bell = exp(-edge * edge);
    let spread = max(arm * 1.4, 0.1);
    let k2 = min(k * 2.5, 1.6);
    let phase = (along - abs(side) / spread) * k2;
    let c = cos(phase);
    let s = sin(phase);
    return vec3<f32>(
        bell * c,
        -k2 * bell * s,
        sign * bell * (-2.0 * edge / width * c + k2 / spread * s),
    );
}

fn wake_head_effects(head: WakeHead, p: vec2<f32>, time: f32) -> vec4<f32> {
    if (head.count < 2u || head.beam <= 0.0 || head.lifetime <= 0.0) {
        return vec4<f32>(0.0);
    }
    let stem = wakes.nodes[head.first];
    let off = p - stem.position;
    if (head.reach > 0.0 && dot(off, off) > head.reach * head.reach) {
        return vec4<f32>(0.0);
    }

    let beam = head.beam;
    let stem_dir = wake_unit(stem.tangent);
    let stem_side = wake_perp(stem_dir);
    let stem_pace = max(stem.speed, 0.1);
    let stem_drive = clamp(stem.speed / max(head.full_speed, 0.1), 0.0, 1.0);
    let stem_glow = head.gain * stem_drive * (1.0 + WAKE_RUN_BOOST * stem_drive) * max(1.0 - (time - stem.birth) / head.lifetime, 0.0);

    let stem_arm = wake_arm_slope(stem_pace, head.length, head.arm_slope);
    let ahead = dot(off, stem_dir);
    let athwart = dot(off, stem_side);
    let arc_reach = head.length * 0.5 + beam * WAKE_ARC_REACH;
    let bow = wake_arc(head.length * 0.5 - ahead, athwart, beam, stem_arm, beam * WAKE_ARC_WIDTH, arc_reach);
    let stern = wake_arc(-head.length * 0.5 - ahead, athwart, beam, stem_arm, beam * WAKE_ARC_WIDTH, arc_reach);
    var height = stem_glow * (WAKE_BOW_LIFT * bow.x + WAKE_STERN_LIFT * stern.x);
    var slope = -stem_dir * stem_glow * (WAKE_BOW_LIFT * bow.y + WAKE_STERN_LIFT * stern.y)
        + stem_side * stem_glow * (WAKE_BOW_LIFT * bow.z + WAKE_STERN_LIFT * stern.z);
    var foam = 0.0;
    let bow_band = 1.0 - smoothstep(beam * 0.5, beam * 3.0, abs(ahead - head.length * 0.5));
    let athwart_fall = athwart / (beam * 0.9);
    foam = stem_glow * WAKE_BOW_FOAM * exp(-athwart_fall * athwart_fall) * bow_band;

    let last = head.first + min(head.count, WAKE_NODES_PER_HEAD) - 1u;
    var along = 0.0;
    var side = 1.0e5;
    var age = 1.0e5;
    var pace = stem_pace;
    var best = 1.0e10;
    var second = 1.0e10;
    var track = stem_dir;
    var along_b = 0.0;
    var side_b = 1.0e5;
    var age_b = 1.0e5;
    var pace_b = stem_pace;
    var track_b = stem_dir;
    for (var i: u32 = head.first; i + 1u <= last; i = i + 1u) {
        let node = wakes.nodes[i];
        let next = wakes.nodes[i + 1u];
        let span = next.position - node.position;
        let near = p - node.position;
        let t = clamp(dot(near, span) / max(dot(span, span), 1.0e-4), 0.0, 1.0);
        let offset = near - span * t;
        let distance = dot(offset, offset);
        let here_track = wake_unit(mix(node.tangent, next.tangent, t));
        let here_along = mix(node.arc, next.arc, t);
        let here_side = dot(offset, wake_perp(here_track));
        let here_age = mix(time - node.birth, time - next.birth, t);
        let here_pace = max(mix(node.speed, next.speed, t), 0.1);
        if (distance < best) {
            second = best;
            track_b = track;
            along_b = along;
            side_b = side;
            age_b = age;
            pace_b = pace;
            best = distance;
            track = here_track;
            along = here_along;
            side = here_side;
            age = here_age;
            pace = here_pace;
        } else if (distance < second) {
            second = distance;
            track_b = here_track;
            along_b = here_along;
            side_b = here_side;
            age_b = here_age;
            pace_b = here_pace;
        }
    }
    let join = 0.5 + 0.5 * smoothstep(0.0, WAKE_JOIN_BLEND, sqrt(second) - sqrt(best));
    track = normalize(mix(track_b, track, join));
    along = mix(along_b, along, join);
    side = mix(side_b, side, join);
    age = mix(age_b, age, join);
    pace = mix(pace_b, pace, join);

    let arm = wake_arm_slope(pace, head.length, head.arm_slope);
    let reach = beam * 0.5 + arm * along + WAKE_MARGIN;
    let edge = 1.0 - smoothstep(0.65, 1.0, sqrt(min(best, reach * reach)) / reach);
    let fade = max(1.0 - age / head.lifetime, 0.0);
    let stern_at = head.length * 0.5;
    let sternward = smoothstep(stern_at - beam * 0.35, stern_at + beam * 0.5, along);
    let trail_along = max(along - stern_at, 0.0);
    let drive = clamp(pace / max(head.full_speed * WAKE_RUN_REF, 0.1), 0.0, 3.0);
    let run = 1.0 + WAKE_RUN_BOOST * drive;
    let k = min(WAKE_GRAVITY / max(pace * pace, 0.25), WAKE_MAX_K);
    let glow = head.gain * drive * run * fade * sternward;
    let swell = glow * fade;

    if (swell > 0.0 && best < reach * reach) {
        let web = cellular_seams_2d(
            p * WAKE_WEB_SCALE + vec2<f32>(time * WAKE_WEB_DRIFT, 0.0),
            WAKE_WEB_SEAM,
        );
        let lace = 0.62 + 0.38 * web;
        let churn = scrolling_fbm_2d(p * 0.45, time);
        let channel = min(beam * 0.5 + arm * trail_along, beam * WAKE_CHANNEL);
        let roller = wake_roller(channel, trail_along, side, max(k, WAKE_ROLLER_K_FLOOR));
        let roller_lift = swell * edge * WAKE_ROLLER_LIFT * exp(-trail_along * WAKE_ROLLER_DECAY);
        height = height + roller_lift * roller.x;
        slope = slope
            - track * (roller_lift * roller.y)
            + wake_perp(track) * (roller_lift * roller.z);

        let arm_wedge = beam * 0.5 + arm * trail_along;
        let arm_glow = head.gain * drive * run * head.chop * WAKE_DIVER_LIFT * fade * sternward * edge;
        let feather = wake_arm_band(WAKE_ARM_BAND, arm_wedge, arm, trail_along, side, min(k * 3.0, WAKE_MAX_K));
        height = height + arm_glow * feather.x;
        slope = slope - track * (arm_glow * feather.y) + wake_perp(track) * (arm_glow * feather.z);
        let skirt = (abs(side) - arm_wedge) / WAKE_ARM_FOAM;
        foam = foam + exp(-skirt * skirt) * arm_glow * WAKE_ARM_FOAM_GAIN * WAKE_FOAM_GAIN * lace;

        let band = beam * (0.22 + 0.018 * min(age, head.lifetime)) * head.width;
        let age_frac = clamp(age / head.lifetime, 0.0, 1.0);
        let tear = mix(1.0, smoothstep(0.25, 0.85, churn), age_frac);
        let core = exp(-(side / band) * (side / band)) * exp(-trail_along * WAKE_STEM_DECAY) * lace * (0.5 + churn) * tear;
        foam = foam + clamp(core * glow * edge * WAKE_FOAM_GAIN, 0.0, 1.0);

        let near_stern = 1.0 - smoothstep(stern_at, stern_at + beam * 3.5, along);
        foam = foam + clamp(0.45 + churn, 0.0, 1.0) * near_stern * glow * edge * WAKE_CHURN_FOAM;

        let churn_x = scrolling_fbm_2d(p * 0.45 + vec2<f32>(WAKE_CHURN_STEP, 0.0), time);
        let churn_z = scrolling_fbm_2d(p * 0.45 + vec2<f32>(0.0, WAKE_CHURN_STEP), time);
        let chaos = (0.35 + churn) * glow * edge * WAKE_CHURN_SLOPE;
        slope = slope + vec2<f32>(churn_x - churn, churn_z - churn) * (chaos / WAKE_CHURN_STEP);
    }
    return vec4<f32>(height, slope.x, slope.y, min(foam, 1.0));
}

fn wake_surge_effects(surge: WakeSurge, p: vec2<f32>, time: f32) -> vec4<f32> {
    if (surge.lifetime <= 0.0 || surge.gain <= 0.0) {
        return vec4<f32>(0.0);
    }
    let off = p - surge.position;
    let reach = surge.beam * SURGE_REACH;
    let off2 = dot(off, off);
    let reach2 = reach * reach;
    if (off2 > reach2) {
        return vec4<f32>(0.0);
    }
    var reach_fade = 1.0;
    if (off2 > reach2 * 0.49) {
        reach_fade = 1.0 - smoothstep(reach * 0.7, reach, sqrt(off2));
    }
    let dir = wake_unit(surge.direction);
    let behind = -dot(off, dir);
    let side = dot(off, wake_perp(dir));
    let fade = max(1.0 - surge.age / surge.lifetime, 0.0);
    let drive = clamp(surge.speed / max(surge.initial_speed, 0.1), 0.0, 1.0);
    let glow = surge.gain * fade * drive;
    let arm = wake_arm_slope(surge.speed, surge.length, WAKE_KELVIN_SLOPE);
    let width = surge.beam * (SURGE_WIDTH + SURGE_SPREAD * surge.age);
    let arc = wake_arc(behind, side, surge.beam, arm, width, surge.beam * SURGE_ARC_REACH);
    let lace = cellular_seams_2d(
        vec2<f32>(behind, side) * WAKE_WEB_SCALE + vec2<f32>(time * WAKE_WEB_DRIFT, 0.0),
        WAKE_WEB_SEAM,
    );
    let lift = glow * SURGE_LIFT;
    let slope = -dir * (arc.y * lift) + wake_perp(dir) * (arc.z * lift);
    let foam = arc.x * glow * SURGE_FOAM * (0.45 + 0.55 * lace);
    return vec4<f32>(arc.x * lift, slope.x, slope.y, min(foam, 1.0)) * reach_fade;
}

fn wake_effects(p: vec2<f32>, time: f32) -> vec4<f32> {
    var total = vec4<f32>(0.0);
    for (var head: u32 = 0u; head < WAKE_HEADS; head = head + 1u) {
        total = total + wake_head_effects(wakes.heads[head], p, time);
    }
    for (var index: u32 = 0u; index < WAKE_SURGES; index = index + 1u) {
        if (index >= wakes.surge_count) {
            break;
        }
        total = total + wake_surge_effects(wakes.surges[index], p, time);
    }
    return total;
}
