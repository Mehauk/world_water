#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WaterQuality {
    Mobile,
    Console,
    Pc,
}

#[derive(bevy::prelude::Resource, Clone, Copy, Debug, PartialEq)]
pub struct WaterQualityConfig {
    pub swe_resolution: usize,
    pub swe_substeps: u32,
    pub surface_wave_resolution: usize,
    pub prepass_scale: f32,
    pub viewport_px: u32,
    pub fft_resolution: usize,
    pub fft_live: bool,
    pub waterfall_particles: bool,
    pub foam_advected: bool,
    pub hex_tiled_lean: bool,
    pub volumetric_underwater: bool,
    pub ocean_subd_max_level: u32,
    pub vt_pool_px: usize,
    pub ssr_steps: u32,
    pub shaft_steps: u32,
}

impl Default for WaterQualityConfig {
    fn default() -> Self {
        Self::tier(WaterQuality::Console)
    }
}

impl WaterQualityConfig {
    pub fn tier(tier: WaterQuality) -> Self {
        match tier {
            WaterQuality::Mobile => Self {
                swe_resolution: 256,
                swe_substeps: 2,
                surface_wave_resolution: 512,
                prepass_scale: 0.5,
                viewport_px: 1080,
                fft_resolution: 128,
                fft_live: false,
                waterfall_particles: false,
                foam_advected: false,
                hex_tiled_lean: false,
                volumetric_underwater: false,
                ocean_subd_max_level: 5,
                vt_pool_px: 1024,
                ssr_steps: 0,
                shaft_steps: 0,
            },
            WaterQuality::Console => Self {
                swe_resolution: 512,
                swe_substeps: 4,
                surface_wave_resolution: 1024,
                prepass_scale: 0.75,
                viewport_px: 1080,
                fft_resolution: 128,
                fft_live: true,
                waterfall_particles: true,
                foam_advected: true,
                hex_tiled_lean: true,
                volumetric_underwater: false,
                ocean_subd_max_level: 6,
                vt_pool_px: 2048,
                ssr_steps: 16,
                shaft_steps: 8,
            },
            WaterQuality::Pc => Self {
                swe_resolution: 1024,
                swe_substeps: 4,
                surface_wave_resolution: 1024,
                prepass_scale: 1.0,
                viewport_px: 1440,
                fft_resolution: 256,
                fft_live: true,
                waterfall_particles: true,
                foam_advected: true,
                hex_tiled_lean: true,
                volumetric_underwater: true,
                ocean_subd_max_level: 8,
                vt_pool_px: 8192,
                ssr_steps: 24,
                shaft_steps: 16,
            },
        }
    }

    pub fn prepass_texels(&self) -> usize {
        ((self.viewport_px as f32 * self.prepass_scale) as usize).max(1)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PassBudget {
    pub swe_ms: f32,
    pub surface_wave_ms: f32,
    pub prepass_ms: f32,
    pub particles_ms: f32,
    pub foam_ms: f32,
    pub lighting_ms: f32,
}

impl PassBudget {
    pub fn tier(tier: WaterQuality) -> Self {
        match tier {
            WaterQuality::Mobile => Self {
                swe_ms: 1.0,
                surface_wave_ms: 1.0,
                prepass_ms: 0.5,
                particles_ms: 0.0,
                foam_ms: 0.0,
                lighting_ms: 1.0,
            },
            WaterQuality::Console => Self {
                swe_ms: 0.5,
                surface_wave_ms: 0.1,
                prepass_ms: 0.5,
                particles_ms: 0.025,
                foam_ms: 0.028,
                lighting_ms: 1.8,
            },
            WaterQuality::Pc => Self {
                swe_ms: 0.5,
                surface_wave_ms: 0.1,
                prepass_ms: 0.5,
                particles_ms: 0.025,
                foam_ms: 0.028,
                lighting_ms: 1.8,
            },
        }
    }

    pub fn total_ms(&self) -> f32 {
        self.swe_ms
            + self.surface_wave_ms
            + self.prepass_ms
            + self.particles_ms
            + self.foam_ms
            + self.lighting_ms
    }
}

pub const SWE_PERSISTENT_BUFFERS: usize = 5;
pub const SWE_TEMPORARY_BUFFERS: usize = 2;
pub const SURFACE_WAVE_F16_TEXTURES: usize = 3;
pub const SURFACE_WAVE_R8_TEXTURES: usize = 2;
pub const FFT_SPECTRUM_BYTES: usize = 12;
pub const FFT_PINGPONG_BYTES: usize = 48;
pub const FFT_CASCADES: usize = 3;
pub const FFT_LIVE_BYTES_PER_TEXEL: usize = 284;
pub const PREPASS_BYTES_PER_TEXEL: usize = 12;
pub const VT_PAGE_BYTES: usize = 128 * 128 * 2;
pub const VT_PAGE_STRIDE_PX: usize = 130;

pub fn vt_pool_tile_count(pool_px: usize) -> usize {
    let per_axis = (pool_px / VT_PAGE_STRIDE_PX).max(1);
    per_axis * per_axis
}

pub fn vram_bytes(config: &WaterQualityConfig) -> usize {
    let swe = (config.swe_resolution * config.swe_resolution)
        * (SWE_PERSISTENT_BUFFERS + SWE_TEMPORARY_BUFFERS)
        * 2;
    let surface = (config.surface_wave_resolution * config.surface_wave_resolution)
        * (SURFACE_WAVE_F16_TEXTURES * 2 + SURFACE_WAVE_R8_TEXTURES);
    let fft = if config.fft_resolution > 0 {
        if config.fft_live {
            config.fft_resolution
                * config.fft_resolution
                * FFT_LIVE_BYTES_PER_TEXEL
                * FFT_CASCADES
        } else {
            config.fft_resolution * config.fft_resolution * (FFT_SPECTRUM_BYTES + FFT_PINGPONG_BYTES)
        }
    } else {
        0
    };
    let prepass = config.prepass_texels() * config.prepass_texels() * PREPASS_BYTES_PER_TEXEL;
    let vt = vt_pool_tile_count(config.vt_pool_px) * VT_PAGE_BYTES;
    swe + surface + fft + prepass + vt
}

pub fn swe_step_budget(config: &WaterQualityConfig) -> f32 {
    let budget = PassBudget::tier(WaterQuality::Console).swe_ms;
    budget / config.swe_substeps.max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_config_is_the_console_tier() {
        assert_eq!(
            WaterQualityConfig::default(),
            WaterQualityConfig::tier(WaterQuality::Console)
        );
    }

    #[test]
    fn the_tiers_scale_monotonically() {
        let mobile = WaterQualityConfig::tier(WaterQuality::Mobile);
        let console = WaterQualityConfig::tier(WaterQuality::Console);
        let pc = WaterQualityConfig::tier(WaterQuality::Pc);
        for (small, big) in [(mobile, console), (console, pc)] {
            assert!(small.swe_resolution <= big.swe_resolution);
            assert!(small.surface_wave_resolution <= big.surface_wave_resolution);
            assert!(small.prepass_scale <= big.prepass_scale);
            assert!(small.fft_resolution <= big.fft_resolution);
            assert!(small.vt_pool_px <= big.vt_pool_px);
            assert!(small.ocean_subd_max_level <= big.ocean_subd_max_level);
            if small.waterfall_particles {
                assert!(big.waterfall_particles);
            }
            if small.hex_tiled_lean {
                assert!(big.hex_tiled_lean);
            }
            if small.fft_live {
                assert!(big.fft_live);
            }
            assert!(small.ssr_steps <= big.ssr_steps);
            assert!(small.shaft_steps <= big.shaft_steps);
        }
    }

    #[test]
    fn the_mobile_tier_drops_the_expensive_features() {
        let mobile = WaterQualityConfig::tier(WaterQuality::Mobile);
        assert!(!mobile.waterfall_particles);
        assert!(!mobile.foam_advected);
        assert!(!mobile.hex_tiled_lean);
        assert!(!mobile.volumetric_underwater);
        assert!(!mobile.fft_live, "mobile keeps the baked FFT frames");
        assert_eq!(mobile.ssr_steps, 0, "mobile falls back to the sky gradient");
        let pc = WaterQualityConfig::tier(WaterQuality::Pc);
        assert!(
            pc.waterfall_particles
                && pc.foam_advected
                && pc.hex_tiled_lean
                && pc.volumetric_underwater
                && pc.fft_live
        );
        assert!(pc.ssr_steps >= 24);
    }

    #[test]
    fn the_console_budgets_match_the_gdc_slides() {
        let console = PassBudget::tier(WaterQuality::Console);
        assert!((console.swe_ms - 0.5).abs() < 1.0e-6);
        assert!((console.surface_wave_ms - 0.1).abs() < 1.0e-6);
        assert!((console.prepass_ms - 0.5).abs() < 1.0e-6);
        assert!(console.total_ms() < 3.0);
        assert!(
            swe_step_budget(&WaterQualityConfig::tier(WaterQuality::Console)) <= 0.125 + 1.0e-6
        );
    }

    #[test]
    fn the_vram_footprint_matches_the_hand_computation() {
        let console = WaterQualityConfig::tier(WaterQuality::Console);
        let swe = 512 * 512 * 7 * 2;
        let surface = 1024 * 1024 * 8;
        let fft = 128 * 128 * FFT_LIVE_BYTES_PER_TEXEL * FFT_CASCADES;
        let prepass = (1080.0 * 0.75) as usize;
        let prepass = prepass * prepass * 12;
        let vt = vt_pool_tile_count(2048) * VT_PAGE_BYTES;
        assert_eq!(vram_bytes(&console), swe + surface + fft + prepass + vt);
        assert_eq!(vt_pool_tile_count(8192), 63 * 63);
        assert_eq!(vt_pool_tile_count(1024), 7 * 7);
    }

    #[test]
    fn the_vram_footprint_grows_with_the_tier() {
        let mobile = vram_bytes(&WaterQualityConfig::tier(WaterQuality::Mobile));
        let console = vram_bytes(&WaterQualityConfig::tier(WaterQuality::Console));
        let pc = vram_bytes(&WaterQualityConfig::tier(WaterQuality::Pc));
        assert!(mobile < console && console < pc);
        assert!(
            pc < 512 * 1024 * 1024,
            "the PC tier must fit a console VRAM budget"
        );
    }

    #[test]
    fn the_prepass_scales_with_the_viewport() {
        let mut config = WaterQualityConfig::tier(WaterQuality::Pc);
        assert_eq!(config.prepass_texels(), 1440);
        config.prepass_scale = 0.5;
        assert_eq!(config.prepass_texels(), 720);
    }
}
