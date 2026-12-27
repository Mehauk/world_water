const OBSTACLE_FOAM_BAND: f32 = 0.9;
const OBSTACLE_FOAM_CALM: f32 = 0.26;
const OBSTACLE_SPLASH_REACH: f32 = 0.5;
const OBSTACLE_DEFLECT_BAND: f32 = 1.5;
const OBSTACLE_FLANK_GAIN: f32 = 0.55;
const OBSTACLE_WAKE_REACH: f32 = 1.6;
const OBSTACLE_PILLOW_REACH: f32 = 1.6;
const OBSTACLE_PILLOW_GAIN: f32 = 0.08;
const OBSTACLE_GRAVITY: f32 = 9.81;
const OBSTACLE_BREAK_FLOOR: f32 = 0.3;
const OBSTACLE_BREAK_GAIN: f32 = 3.8;
const OBSTACLE_WAKE_SLOPE_GAIN: f32 = 1.5;
const OBSTACLE_WAKE_SPEED_MIN: f32 = 0.35;
const OBSTACLE_WAKE_FLOW_GAIN: f32 = 1.6;

fn breaking_proxy(slope_length: f32, steepness: f32, ocean: bool) -> f32 {
    return slope_length * select(smoothstep(0.05, 0.3, steepness), 1.0, ocean);
}

fn rock_washes(obs: vec4<f32>, water_y: f32) -> bool {
    return obs.w >= water_y - OBSTACLE_SPLASH_REACH;
}

fn rock_foam_ring(obs: vec4<f32>) -> f32 {
    if (obs.x < 0.0 || obs.x > OBSTACLE_FOAM_BAND) {
        return 0.0;
    }
    return 1.0 - smoothstep(0.0, OBSTACLE_FOAM_BAND, obs.x);
}

fn rock_break_foam(obs: vec4<f32>, surge: f32, water_y: f32) -> f32 {
    if (!rock_washes(obs, water_y)) {
        return 0.0;
    }
    return clamp(rock_foam_ring(obs) * surge, 0.0, 1.0);
}

fn rock_break_surge(crest: f32) -> f32 {
    return OBSTACLE_FOAM_CALM + max(crest - OBSTACLE_BREAK_FLOOR, 0.0) * OBSTACLE_BREAK_GAIN;
}

fn rock_foam_edge(obs: vec4<f32>, crest: f32, water_y: f32) -> f32 {
    return rock_break_foam(obs, rock_break_surge(crest), water_y);
}

fn deflect_flow(velocity: vec2<f32>, obs: vec4<f32>) -> vec2<f32> {
    if (obs.x > OBSTACLE_DEFLECT_BAND) {
        return velocity;
    }
    let mask = 1.0 - smoothstep(0.0, OBSTACLE_DEFLECT_BAND, max(obs.x, 0.0));
    let grad = obs.yz;
    let inward = min(dot(velocity, grad), 0.0);
    let deflected = velocity - grad * inward * mask;
    let speed = length(velocity);
    if (speed < 0.01) {
        return deflected;
    }
    let flank = 1.0 - abs(dot(velocity / speed, grad));
    return deflected * (1.0 + OBSTACLE_FLANK_GAIN * flank * mask);
}

fn rock_wake_foam(obs: vec4<f32>, velocity: vec2<f32>, water_y: f32, crest: f32) -> f32 {
    if (obs.x < 0.0 || obs.x > OBSTACLE_WAKE_REACH) {
        return 0.0;
    }
    if (!rock_washes(obs, water_y)) {
        return 0.0;
    }
    let speed = length(velocity);
    if (speed < 0.1) {
        return 0.0;
    }
    let lee = dot(velocity / speed, obs.yz);
    if (lee < 0.2) {
        return 0.0;
    }
    let flow = max(crest - OBSTACLE_BREAK_FLOOR, (speed - OBSTACLE_WAKE_SPEED_MIN) * OBSTACLE_WAKE_FLOW_GAIN);
    let plume = (1.0 - smoothstep(0.0, OBSTACLE_WAKE_REACH, obs.x)) * smoothstep(0.2, 0.9, lee);
    return clamp(plume * flow * OBSTACLE_WAKE_SLOPE_GAIN, 0.0, 1.0);
}

fn rock_pillow_slope(obs: vec4<f32>, velocity: vec2<f32>) -> vec2<f32> {
    if (obs.x < 0.0 || obs.x > OBSTACLE_PILLOW_REACH) {
        return vec2<f32>(0.0);
    }
    let speed = length(velocity);
    let facing = dot(velocity, -obs.yz) / max(speed, 0.001);
    if (facing < 0.3) {
        return vec2<f32>(0.0);
    }
    let height = OBSTACLE_PILLOW_GAIN * speed * speed / OBSTACLE_GRAVITY * facing;
    return -obs.yz * height / OBSTACLE_PILLOW_REACH;
}

fn waterfall_spray_widen(obs: vec4<f32>, water_y: f32, crest: f32) -> f32 {
    if (obs.x > 0.6 || water_y > obs.w + 0.5) {
        return 0.0;
    }
    let band = 1.0 - smoothstep(0.0, 0.6, max(obs.x, 0.0));
    return band * smoothstep(OBSTACLE_BREAK_FLOOR, OBSTACLE_BREAK_FLOOR + 0.4, crest);
}

fn waterfall_thickness(obs: vec4<f32>, thickness: f32) -> f32 {
    return thickness * smoothstep(-0.2, 0.2, obs.x);
}
