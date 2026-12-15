use crate::render::SwellWave;
use bevy::prelude::*;

pub const GRAVITY: f32 = 9.81;
pub const AIR_WATER_DENSITY_RATIO: f32 = 0.0012;
pub const WIND_DRAG: f32 = 0.002;
pub const GERSTNER_STEEPNESS: f32 = 0.9;
pub const AMPLITUDE_RATIO: f32 = 0.03;
pub const DIRECTION_SPREAD: f32 = 0.6;

const BEAUFORT_LOWER: [f32; 13] = [
    0.0, 0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.6,
];

#[derive(bevy::prelude::Resource, Clone, Copy, Debug, PartialEq)]
pub struct SurfaceForcing {
    pub wind_speed: f32,
    pub wind_direction: Vec2,
    pub temperature: f32,
    pub rain_rate: f32,
    pub fetch: f32,
}

impl Default for SurfaceForcing {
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

impl SurfaceForcing {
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
        let wind_length = 2.0 * std::f32::consts::PI * self.wind_speed.powi(2) / (0.5476 * GRAVITY);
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

pub fn gerstner_wave(forcing: &SurfaceForcing, rng: &mut u32, num_waves: u32) -> SwellWave {
    let median = forcing.median_swell_length();
    let wavelength = median * (0.5 + 1.5 * next_unit(rng));
    let amplitude = wavelength * AMPLITUDE_RATIO;
    let k = std::f32::consts::TAU / wavelength;
    let omega = (GRAVITY * k).sqrt();
    let angle = (next_unit(rng) - 0.5) * DIRECTION_SPREAD;
    let (s, c) = angle.sin_cos();
    let direction = vec2(
        forcing.wind_direction.x * c - forcing.wind_direction.y * s,
        forcing.wind_direction.x * s + forcing.wind_direction.y * c,
    )
    .normalize();
    SwellWave {
        direction,
        amplitude,
        wavelength,
        speed: GRAVITY / omega,
        steepness: GERSTNER_STEEPNESS / (k * amplitude * num_waves as f32),
        pad0: 0.0,
        pad1: 0.0,
    }
}

pub fn gerstner_steepness_sum(waves: &[SwellWave]) -> f32 {
    waves
        .iter()
        .map(|w| w.steepness * (std::f32::consts::TAU / w.wavelength) * w.amplitude)
        .sum()
}

impl SurfaceForcing {
    pub fn fft_spectrum(
        &self,
        resolution: usize,
        tile_size: f32,
        loop_period: f32,
    ) -> crate::ocean::gpu_fft::WindSpectrum {
        crate::ocean::gpu_fft::WindSpectrum {
            resolution,
            tile_size,
            wind_speed: self.wind_speed,
            wind_direction: self.wind_direction,
            gamma: 3.3,
            loop_period,
            choppiness: 0.9,
            min_wavelength: crate::ocean::gpu_fft::NO_BAND.0,
            max_wavelength: crate::ocean::gpu_fft::NO_BAND.1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weather_drives_the_whole_surface_pipeline() {
        use crate::bodies::WaterBodyId;
        use crate::ocean::gpu_fft::{spectrum_variance, synthesize};
        use crate::query::{FloatingHull, WaterQuery, WaterSample, step_hull};
        use crate::simulation::surface_waves::{SurfaceWaveField, SurfaceWaveParams};

        let calm = SurfaceForcing {
            wind_speed: 4.0,
            ..Default::default()
        };
        let storm = SurfaceForcing {
            wind_speed: 16.0,
            ..Default::default()
        };
        let calm_spec = calm.fft_spectrum(64, 64.0, 240.0);
        let storm_spec = storm.fft_spectrum(64, 64.0, 240.0);
        assert!(
            spectrum_variance(&storm_spec) > spectrum_variance(&calm_spec),
            "a storm must carry more swell than a breeze"
        );

        let field = synthesize(&storm_spec, 2.0, 3);
        let n = 64usize;
        let heights = field.height;
        let at = |p: Vec2| -> f32 {
            let x = (p.x as usize) % n;
            let y = (p.y as usize) % n;
            heights[y * n + x]
        };
        let mut query = WaterQuery::new();
        let swell_grid = heights.clone();
        query.push(move |p| {
            let x = (p.x as usize) % n;
            let y = (p.y as usize) % n;
            Some(WaterSample {
                surface: swell_grid[y * n + x],
                normal: Vec3::Y,
                velocity: Vec3::ZERO,
                depth: 5.0,
                body: WaterBodyId::OCEAN,
            })
        });

        let swell = heights.iter().fold(0.0f32, |acc, h| acc.max(h.abs()));
        assert!(swell > 0.01, "the storm synthesizes visible swell: {swell}");
        let (peak, _) = heights
            .iter()
            .enumerate()
            .fold(
                (0usize, f32::MIN),
                |acc, (i, h)| if *h > acc.1 { (i, *h) } else { acc },
            );
        let crest = vec2((peak % n) as f32 + 0.5, (peak / n) as f32 + 0.5);
        let mut hull = FloatingHull::new(500.0, 1.0);
        hull.drag_coefficient = 200.0;
        hull.position = vec3(crest.x, 0.0, crest.y);
        for _ in 0..1800 {
            step_hull(&mut hull, &query, Some(crest), 1.0 / 60.0);
        }
        assert!(
            (hull.position.y - at(crest)).abs() < 0.05,
            "the hull settles on the synthesized swell crest: y {} vs surface {}",
            hull.position.y,
            at(crest)
        );

        hull.velocity.y = -2.0;
        let emission = step_hull(&mut hull, &query, Some(crest), 1.0 / 60.0);
        let strength = emission
            .stamp
            .expect("a descending hull near the player stamps")
            .1;
        let mut waves = SurfaceWaveField::new(32, SurfaceWaveParams::default());
        waves.stamp(4, 4, strength);
        let mut ripple = 0.0f32;
        for _ in 0..120 {
            waves.step();
            ripple = ripple.max(waves.sample(IVec2::new(10, 4)).abs());
        }
        assert!(
            ripple > 1.0e-4,
            "the hull's stamp radiates through the surface wave field: {ripple}"
        );
    }

    #[test]
    fn the_beaufort_scale_tracks_wind_speed() {
        let calm = SurfaceForcing {
            wind_speed: 0.2,
            ..Default::default()
        };
        assert_eq!(calm.beaufort(), 0);
        let breeze = SurfaceForcing {
            wind_speed: 5.0,
            ..Default::default()
        };
        assert_eq!(breeze.beaufort(), 3);
        let gale = SurfaceForcing {
            wind_speed: 20.0,
            ..Default::default()
        };
        assert_eq!(gale.beaufort(), 8);
        let storm = SurfaceForcing {
            wind_speed: 35.0,
            ..Default::default()
        };
        assert_eq!(storm.beaufort(), 12);
    }

    #[test]
    fn the_gerstner_sweep_never_loops() {
        for force in 1..=12 {
            let lower = BEAUFORT_LOWER[force as usize];
            let weather = SurfaceForcing {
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
                let k = std::f32::consts::TAU / wave.wavelength;
                peak = peak.max(wave.steepness * k * wave.amplitude);
            }
            assert!(
                peak * num_waves as f32 <= 1.0 + 1.0e-4,
                "beaufort {force}: sum of Q k A must stay at or below one: {}",
                peak * num_waves as f32
            );
        }
    }

    #[test]
    fn sub_metre_swell_stays_below_the_looping_threshold() {
        let ripple = SurfaceForcing {
            wind_speed: 0.4,
            ..Default::default()
        };
        let num_waves = 32;
        let mut rng = 9_021_001;
        let waves: Vec<SwellWave> = (0..num_waves)
            .map(|_| gerstner_wave(&ripple, &mut rng, num_waves))
            .collect();
        assert!(
            waves.iter().all(|w| w.wavelength < 1.0),
            "a 0.4 m/s breeze must raise sub-metre waves only"
        );
        let shader_loop_sum: f32 = waves
            .iter()
            .map(|w| w.steepness * (std::f32::consts::TAU / w.wavelength) * w.amplitude)
            .sum();
        assert!(
            shader_loop_sum <= 1.0 + 1.0e-4,
            "sub-metre waves must not loop the surface: sum of Q k A = {shader_loop_sum}"
        );
        assert!(
            (gerstner_steepness_sum(&waves) - shader_loop_sum).abs() <= 1.0e-4,
            "gerstner_steepness_sum must measure the shader's Q k A loop condition"
        );
    }

    #[test]
    fn evaporation_grows_with_wind_and_heat() {
        let base = SurfaceForcing::default();
        let windy = SurfaceForcing {
            wind_speed: 20.0,
            ..Default::default()
        };
        let hot = SurfaceForcing {
            temperature: 35.0,
            ..Default::default()
        };
        assert!(windy.evaporation_per_hour() > base.evaporation_per_hour());
        assert!(hot.evaporation_per_hour() > base.evaporation_per_hour());
    }

    #[test]
    fn whitecaps_need_a_fresh_breeze() {
        let light = SurfaceForcing {
            wind_speed: 5.0,
            ..Default::default()
        };
        assert_eq!(light.whitecap_fraction(), 0.0);
        let fresh = SurfaceForcing {
            wind_speed: 12.0,
            ..Default::default()
        };
        let storm = SurfaceForcing {
            wind_speed: 28.0,
            ..Default::default()
        };
        assert!(storm.whitecap_fraction() > fresh.whitecap_fraction());
    }

    #[test]
    fn rain_rate_drives_drops_and_fill() {
        let dry = SurfaceForcing::default();
        let wet = SurfaceForcing {
            rain_rate: 0.01,
            ..Default::default()
        };
        assert_eq!(dry.raindrop_rate(), 0.0);
        assert!(wet.raindrop_rate() > 0.0);
        assert!(
            SurfaceForcing {
                rain_rate: 0.05,
                ..Default::default()
            }
            .raindrop_rate()
                > wet.raindrop_rate()
        );
    }
}
