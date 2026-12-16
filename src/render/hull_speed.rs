use std::collections::HashMap;

use bevy::prelude::*;

const HULL_SPEED_CEILING: f32 = 20.0;

#[derive(Default)]
pub struct HullSpeedHistory {
    last: HashMap<Entity, Vec2>,
}

impl HullSpeedHistory {
    pub fn track(&mut self, entity: Entity, at: Vec2, dt: f32) -> f32 {
        let Some(previous) = self.last.insert(entity, at) else {
            return 0.0;
        };
        if dt <= 0.0 {
            return 0.0;
        }
        let travel = previous.distance(at);
        if travel > HULL_SPEED_CEILING * dt {
            return 0.0;
        }
        travel / dt
    }

    pub fn forget(&mut self, entity: Entity) {
        self.last.remove(&entity);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(index: usize) -> Entity {
        Entity::from_bits(index as u64)
    }

    #[test]
    fn a_first_sighting_has_no_speed() {
        let mut history = HullSpeedHistory::default();
        assert_eq!(history.track(entity(1), vec2(0.0, 0.0), 1.0 / 60.0), 0.0);
    }

    #[test]
    fn a_cruise_step_reports_its_speed() {
        let mut history = HullSpeedHistory::default();
        let dt = 1.0 / 60.0;
        history.track(entity(1), vec2(0.0, 0.0), dt);
        let speed = history.track(entity(1), vec2(6.0 * dt, 0.0), dt);
        assert!((speed - 6.0).abs() < 1.0e-4, "got {speed}");
    }

    #[test]
    fn a_teleport_reads_as_no_motion_at_all() {
        let mut history = HullSpeedHistory::default();
        let dt = 1.0 / 60.0;
        history.track(entity(1), vec2(0.0, 0.0), dt);
        assert_eq!(history.track(entity(1), vec2(2100.0, 0.0), dt), 0.0);
        let after = history.track(entity(1), vec2(2100.0 + 6.0 * dt, 0.0), dt);
        assert!((after - 6.0).abs() < 0.05, "recovered to {after}");
    }

    #[test]
    fn a_frame_without_time_never_divides_by_zero() {
        let mut history = HullSpeedHistory::default();
        history.track(entity(1), vec2(0.0, 0.0), 1.0 / 60.0);
        assert_eq!(history.track(entity(1), vec2(4.0, 0.0), 0.0), 0.0);
    }

    #[test]
    fn hulls_are_tracked_independently() {
        let mut history = HullSpeedHistory::default();
        let dt = 1.0 / 60.0;
        history.track(entity(1), vec2(0.0, 0.0), dt);
        history.track(entity(2), vec2(50.0, 0.0), dt);
        assert_eq!(history.track(entity(2), vec2(50.0, 0.0), dt), 0.0);
        assert!((history.track(entity(1), vec2(6.0 * dt, 0.0), dt) - 6.0).abs() < 1.0e-4);
    }
}
