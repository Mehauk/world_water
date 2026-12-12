use bevy::prelude::*;
use bevy_shader_kit::SwellWave;

pub const GRAVITY: f32 = 9.81;
pub const AIR_WATER_DENSITY_RATIO: f32 = 0.0012;
pub const WIND_DRAG: f32 = 0.002;
pub const GERSTNER_STEEPNESS: f32 = 0.9;
pub const AMPLITUDE_RATIO: f32 = 0.03;
pub const DIRECTION_SPREAD: f32 = 0.6;

const BEAUFORT_LOWER: [f32; 13] = [
    0.0, 0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.6,
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatherState {
    pub wind_speed: f32,
    pub wind_direction: Vec2,
    pub temperature: f32,
    pub rain_rate: f32,
    pub fetch: f32,
}

impl Default for WeatherState {
    fn default() -> Self {
        Self {
            wind_speed: 4.0,
            wind_direction: Vec2::X,
            temperature: 15.0,
            rain_rate: 0.0,
            fetch: 5_000.0,
        }
    }
}

impl WeatherState {
    pub fn beaufort(&self) -> u32 {
        let mut force = 0;
        for threshold in BEAUFORT_LOWER {
            if self.wind_speed >= threshold {
                force += 1;
            }
        }
        force - 1
    }

    pub fn wind_stress(&self) -> Vec2 {
        let magnitude = AIR_WATER_DENSITY_RATIO * WIND_DRAG * self.wind_speed * self.wind_speed;
        self.wind_direction * magnitude
    }

    pub fn median_swell_length(&self) -> f32 {
        let wind_length = 2.0 * std::f32::consts::PI * self.wind_speed.powi(2)
            / (0.5476 * GRAVITY);
        wind_length.min(1.5 * self.fetch)
    }

    pub fn evaporation_per_hour(&self) -> f32 {
        0.001 * (1.0 + self.wind_speed / 10.0) * (0.06 * (self.temperature - 20.0)).exp()
    }

    pub fn whitecap_fraction(&self) -> f32 {
        if self.wind_speed < 6.0 {
            return 0.0;
        }
        (3.33e-5 * self.wind_speed.powf(3.41)).min(1.0)
    }

    pub fn raindrop_rate(&self) -> f32 {
        self.rain_rate * 2.0e5
    }
}

pub fn next_unit(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state as f32 / u32::MAX as f32
}

pub fn gerstner_wave(weather: &WeatherState, rng: &mut u32, num_waves: u32) -> SwellWave {
    let median = weather.median_swell_length();
    let wavelength = median * (0.5 + 1.5 * next_unit(rng));
    let amplitude = wavelength * AMPLITUDE_RATIO;
    let omega = (GRAVITY * std::f32::consts::TAU / wavelength).sqrt();
    let angle = (next_unit(rng) - 0.5) * DIRECTION_SPREAD;
    let (s, c) = angle.sin_cos();
    let direction = vec2(
        weather.wind_direction.x * c - weather.wind_direction.y * s,
        weather.wind_direction.x * s + weather.wind_direction.y * c,
    )
    .normalize();
    SwellWave {
        direction,
        amplitude,
        wavelength,
        speed: GRAVITY / omega,
        steepness: GERSTNER_STEEPNESS / (omega * amplitude * num_waves as f32),
        pad0: 0.0,
        pad1: 0.0,
    }
}

pub fn gerstner_steepness_sum(waves: &[SwellWave]) -> f32 {
    waves
        .iter()
        .map(|w| {
            let omega = (GRAVITY * std::f32::consts::TAU / w.wavelength).sqrt();
            w.steepness * omega * w.amplitude
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_beaufort_scale_tracks_wind_speed() {
        let calm = WeatherState { wind_speed: 0.2, ..Default::default() };
        assert_eq!(calm.beaufort(), 0);
        let breeze = WeatherState { wind_speed: 5.0, ..Default::default() };
        assert_eq!(breeze.beaufort(), 3);
        let gale = WeatherState { wind_speed: 20.0, ..Default::default() };
        assert_eq!(gale.beaufort(), 8);
        let storm = WeatherState { wind_speed: 35.0, ..Default::default() };
        assert_eq!(storm.beaufort(), 12);
    }

    #[test]
    fn the_gerstner_sweep_never_loops() {
        for force in 1..=12 {
            let lower = BEAUFORT_LOWER[force as usize];
            let weather = WeatherState {
                wind_speed: lower + 0.5,
                ..Default::default()
            };
            let mut rng = 1234 + force;
            let num_waves = 32;
            let mut peak = 0.0f32;
            for _ in 0..64 {
                let wave = gerstner_wave(&weather, &mut rng, num_waves);
                assert!(wave.wavelength >= weather.median_swell_length() * 0.5 - 1.0e-3);
                assert!(wave.wavelength <= weather.median_swell_length() * 2.0 + 1.0e-3);
                assert!(wave.direction.length() > 0.99);
                let single = gerstner_steepness_sum(&[wave]);
                peak = peak.max(single);
            }
            assert!(
                peak * num_waves as f32 <= 1.0 + 1.0e-4,
                "beaufort {force}: sum of Q w A must stay at or below one: {}",
                peak * num_waves as f32
            );
        }
    }

    #[test]
    fn evaporation_grows_with_wind_and_heat() {
        let base = WeatherState::default();
        let windy = WeatherState { wind_speed: 20.0, ..Default::default() };
        let hot = WeatherState { temperature: 35.0, ..Default::default() };
        assert!(windy.evaporation_per_hour() > base.evaporation_per_hour());
        assert!(hot.evaporation_per_hour() > base.evaporation_per_hour());
    }

    #[test]
    fn whitecaps_need_a_fresh_breeze() {
        let light = WeatherState { wind_speed: 5.0, ..Default::default() };
        assert_eq!(light.whitecap_fraction(), 0.0);
        let fresh = WeatherState { wind_speed: 12.0, ..Default::default() };
        let storm = WeatherState { wind_speed: 28.0, ..Default::default() };
        assert!(storm.whitecap_fraction() > fresh.whitecap_fraction());
    }

    #[test]
    fn rain_rate_drives_drops_and_fill() {
        let dry = WeatherState::default();
        let wet = WeatherState { rain_rate: 0.01, ..Default::default() };
        assert_eq!(dry.raindrop_rate(), 0.0);
        assert!(wet.raindrop_rate() > 0.0);
        assert!(
            WeatherState { rain_rate: 0.05, ..Default::default() }.raindrop_rate()
                > wet.raindrop_rate()
        );
    }
}
