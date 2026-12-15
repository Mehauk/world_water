use bevy::{
    prelude::*,
    render::render_resource::ShaderType,
};
use crate::{WaterCaustics, WaterDye, WaterOptics};

pub mod bake;
pub mod flow_edit;
pub mod lbm_bake;
pub mod vt;
pub mod vt_atlas;

pub const MAX_WATER_BODY_MATERIALS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WaterBodyId(pub u16);

impl WaterBodyId {
    pub const OCEAN: WaterBodyId = WaterBodyId(0);

    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub fn shader_id(self) -> u32 {
        self.0 as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WaterBodyKind {
    Ocean,
    RiverSpline,
    LakeBasin,
    CustomMesh,
}

impl WaterBodyKind {
    pub fn as_u32(self) -> u32 {
        match self {
            WaterBodyKind::Ocean => 0,
            WaterBodyKind::RiverSpline => 1,
            WaterBodyKind::LakeBasin => 2,
            WaterBodyKind::CustomMesh => 3,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaveSpectrumWeights {
    pub gerstner: f32,
    pub fft: f32,
    pub fbm_amplitude: f32,
    pub fbm_frequency: f32,
    pub fbm_speed: f32,
    pub pad0: f32,
    pub pad1: f32,
    pub pad2: f32,
}

impl Default for WaveSpectrumWeights {
    fn default() -> Self {
        Self {
            gerstner: 1.0,
            fft: 1.0,
            fbm_amplitude: 0.06,
            fbm_frequency: 0.35,
            fbm_speed: 0.6,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct BodyOverrideChannels {
    pub transparency: f32,
    pub reflection: f32,
    pub fresnel_limit: f32,
    pub roughness_scale: f32,
}

impl Default for BodyOverrideChannels {
    fn default() -> Self {
        Self {
            transparency: 1.0,
            reflection: 1.0,
            fresnel_limit: 1.0,
            roughness_scale: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct LocalReflectionSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl LocalReflectionSphere {
    pub const NONE: Self = Self {
        center: Vec3::ZERO,
        radius: 0.0,
    };

    pub fn is_active(&self) -> bool {
        self.radius > 0.0
    }

    pub fn corrected_eye(&self, eye: Vec3, view_dir: Vec3) -> Vec3 {
        let ec = eye - self.center;
        let f = view_dir.dot(ec);
        let g = ec.dot(ec) - self.radius * self.radius;
        let t = (f * f - g).max(0.0).sqrt() - f;
        ec + view_dir * t
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, ShaderType, Reflect)]
pub struct WaterBodyMaterial {
    pub waves: WaveSpectrumWeights,
    pub overrides: BodyOverrideChannels,
    pub dye: WaterDye,
    pub caustics: WaterCaustics,
    pub optics: WaterOptics,
    pub reflection_sphere: Vec4,
}

impl Default for WaterBodyMaterial {
    fn default() -> Self {
        Self {
            waves: WaveSpectrumWeights::default(),
            overrides: BodyOverrideChannels::default(),
            dye: WaterDye::default(),
            caustics: WaterCaustics::default(),
            optics: WaterOptics::default(),
            reflection_sphere: Vec4::new(0.0, 0.0, 0.0, 0.0),
        }
    }
}

impl WaterBodyMaterial {
    pub fn with_reflection_sphere(mut self, center: Vec3, radius: f32) -> Self {
        self.reflection_sphere = Vec4::new(center.x, center.y, center.z, radius.max(0.0));
        self
    }

    pub fn reflection_sphere_state(&self) -> LocalReflectionSphere {
        LocalReflectionSphere {
            center: self.reflection_sphere.xyz(),
            radius: self.reflection_sphere.w,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum OceanExclusionZone {
    Rect { min: Vec2, max: Vec2 },
    Polygon { points: Vec<Vec2> },
}

impl OceanExclusionZone {
    pub fn rect(min: Vec2, max: Vec2) -> Self {
        Self::Rect {
            min: min.min(max),
            max: min.max(max),
        }
    }

    pub fn polygon(points: Vec<Vec2>) -> Self {
        Self::Polygon { points }
    }

    pub fn contains(&self, point: Vec2) -> bool {
        match self {
            Self::Rect { min, max } => {
                point.x >= min.x && point.x <= max.x && point.y >= min.y && point.y <= max.y
            }
            Self::Polygon { points } => point_in_polygon(point, points),
        }
    }

    pub fn bounds(&self) -> (Vec2, Vec2) {
        match self {
            Self::Rect { min, max } => (*min, *max),
            Self::Polygon { points } => {
                let mut min = Vec2::splat(f32::MAX);
                let mut max = Vec2::splat(f32::MIN);
                for p in points {
                    min = min.min(*p);
                    max = max.max(*p);
                }
                if points.is_empty() {
                    return (Vec2::ZERO, Vec2::ZERO);
                }
                (min, max)
            }
        }
    }
}

pub(crate) fn point_in_polygon(point: Vec2, points: &[Vec2]) -> bool {
    if points.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = points.len() - 1;
    for i in 0..points.len() {
        let a = points[i];
        let b = points[j];
        let crosses = (a.y > point.y) != (b.y > point.y);
        if crosses {
            let t = (point.y - a.y) / (b.y - a.y);
            let x_at = a.x + t * (b.x - a.x);
            if point.x < x_at {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

#[derive(Clone, Debug)]
pub struct WaterBody {
    pub id: WaterBodyId,
    pub kind: WaterBodyKind,
    pub name: String,
    pub base_level: f32,
    pub bounds: (Vec2, Vec2),
    pub material: WaterBodyMaterial,
    pub exclusion_zones: Vec<OceanExclusionZone>,
}

impl WaterBody {
    pub fn new(id: WaterBodyId, kind: WaterBodyKind, name: impl Into<String>) -> Self {
        Self {
            id,
            kind,
            name: name.into(),
            base_level: 0.0,
            bounds: (Vec2::ZERO, Vec2::ZERO),
            material: WaterBodyMaterial::default(),
            exclusion_zones: Vec::new(),
        }
    }

    pub fn covers(&self, point: Vec2) -> bool {
        let (min, max) = self.bounds;
        point.x >= min.x && point.x <= max.x && point.y >= min.y && point.y <= max.y
    }

    pub fn is_excluded(&self, point: Vec2) -> bool {
        self.exclusion_zones.iter().any(|zone| zone.contains(point))
    }
}

#[derive(Resource, Default)]
pub struct WaterBodies {
    bodies: Vec<WaterBody>,
}

impl WaterBodies {
    pub fn insert(&mut self, body: WaterBody) -> Option<WaterBody> {
        let slot = self
            .bodies
            .iter()
            .position(|b| b.id == body.id);
        let replaced = slot.map(|i| std::mem::replace(&mut self.bodies[i], body.clone()));
        if slot.is_none() {
            self.bodies.push(body);
        }
        self.bodies.sort_by_key(|b| b.id);
        replaced
    }

    pub fn remove(&mut self, id: WaterBodyId) -> Option<WaterBody> {
        let slot = self.bodies.iter().position(|b| b.id == id)?;
        Some(self.bodies.remove(slot))
    }

    pub fn get(&self, id: WaterBodyId) -> Option<&WaterBody> {
        self.bodies.iter().find(|b| b.id == id)
    }

    pub fn get_mut(&mut self, id: WaterBodyId) -> Option<&mut WaterBody> {
        self.bodies.iter_mut().find(|b| b.id == id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &WaterBody> {
        self.bodies.iter()
    }

    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub fn body_at(&self, point: Vec2) -> Option<&WaterBody> {
        self.bodies
            .iter()
            .filter(|b| b.covers(point) && !b.is_excluded(point))
            .max_by(|a, b| body_priority(a.kind).cmp(&body_priority(b.kind)))
    }

    pub fn material_slots(&self) -> Vec<WaterBodyMaterial> {
        let mut slots = vec![WaterBodyMaterial::default(); MAX_WATER_BODY_MATERIALS];
        for body in &self.bodies {
            let index = body.id.index();
            if index < slots.len() {
                slots[index] = body.material;
            }
        }
        slots
    }
}

fn body_priority(kind: WaterBodyKind) -> u8 {
    match kind {
        WaterBodyKind::CustomMesh => 3,
        WaterBodyKind::RiverSpline => 2,
        WaterBodyKind::LakeBasin => 1,
        WaterBodyKind::Ocean => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_body(id: u16, kind: WaterBodyKind, min: Vec2, max: Vec2) -> WaterBody {
        let mut body = WaterBody::new(WaterBodyId(id), kind, format!("body{id}"));
        body.bounds = (min, max);
        body
    }

    #[test]
    fn the_sphere_correction_hits_the_probe_surface() {
        let sphere = LocalReflectionSphere { center: vec3(10.0, 20.0, 5.0), radius: 2.0 };
        let from_centre = sphere.corrected_eye(sphere.center, Vec3::Y);
        assert!(
            (from_centre.length() - 2.0).abs() < 1.0e-5,
            "from the centre the corrected vector has radius length: {from_centre}"
        );
        let above = sphere.corrected_eye(sphere.center + vec3(0.0, 0.0, 10.0), -Vec3::Z);
        assert!(
            (above.z + 2.0).abs() < 1.0e-5,
            "looking straight down projects onto the far side: {above}"
        );
        assert!((above.length() - 2.0).abs() < 1.0e-5);
    }

    #[test]
    fn material_size_is_multiple_of_thirty_two() {
        let size = WaterBodyMaterial::min_size();
        assert_eq!(
            size.get() % 32,
            0,
            "the table packs entries at 32 bytes, so an entry may not grow there"
        );
    }

    #[test]
    fn registry_insert_replaces_by_id() {
        let mut bodies = WaterBodies::default();
        bodies.insert(square_body(1, WaterBodyKind::LakeBasin, Vec2::ZERO, Vec2::splat(10.0)));
        let replaced = bodies.insert(square_body(
            1,
            WaterBodyKind::RiverSpline,
            Vec2::ZERO,
            Vec2::splat(20.0),
        ));
        assert!(replaced.is_some());
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies.get(WaterBodyId(1)).unwrap().kind, WaterBodyKind::RiverSpline);
    }

    #[test]
    fn registry_keeps_bodies_sorted_by_id() {
        let mut bodies = WaterBodies::default();
        bodies.insert(square_body(7, WaterBodyKind::Ocean, Vec2::ZERO, Vec2::ONE));
        bodies.insert(square_body(2, WaterBodyKind::LakeBasin, Vec2::ZERO, Vec2::ONE));
        bodies.insert(square_body(9, WaterBodyKind::CustomMesh, Vec2::ZERO, Vec2::ONE));
        let ids: Vec<u16> = bodies.iter().map(|b| b.id.0).collect();
        assert_eq!(ids, vec![2, 7, 9]);
    }

    #[test]
    fn material_slots_index_by_body_id() {
        let mut bodies = WaterBodies::default();
        let mut body = square_body(3, WaterBodyKind::LakeBasin, Vec2::ZERO, Vec2::ONE);
        body.material.dye.beers_law = 2.5;
        bodies.insert(body);
        let slots = bodies.material_slots();
        assert_eq!(slots.len(), MAX_WATER_BODY_MATERIALS);
        assert_eq!(slots[3].dye.beers_law, 2.5);
        assert_eq!(slots[2].dye.beers_law, WaterDye::default().beers_law);
    }

    #[test]
    fn rect_exclusion_zone_contains_and_bounds() {
        let zone = OceanExclusionZone::rect(Vec2::new(4.0, 6.0), Vec2::new(1.0, 2.0));
        assert!(zone.contains(Vec2::new(2.0, 3.0)));
        assert!(!zone.contains(Vec2::new(5.0, 3.0)));
        let (min, max) = zone.bounds();
        assert_eq!(min, Vec2::new(1.0, 2.0));
        assert_eq!(max, Vec2::new(4.0, 6.0));
    }

    #[test]
    fn polygon_exclusion_zone_uses_even_odd_rule() {
        let zone = OceanExclusionZone::polygon(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(0.0, 10.0),
        ]);
        assert!(zone.contains(Vec2::new(5.0, 5.0)));
        assert!(!zone.contains(Vec2::new(11.0, 5.0)));
        let concave = OceanExclusionZone::polygon(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 10.0),
            Vec2::new(5.0, 5.0),
            Vec2::new(0.0, 10.0),
        ]);
        assert!(!concave.contains(Vec2::new(5.0, 8.0)));
        assert!(concave.contains(Vec2::new(5.0, 2.0)));
    }

    #[test]
    fn body_at_prefers_narrower_kind_over_ocean() {
        let mut bodies = WaterBodies::default();
        bodies.insert(square_body(
            0,
            WaterBodyKind::Ocean,
            Vec2::splat(-100.0),
            Vec2::splat(100.0),
        ));
        bodies.insert(square_body(
            1,
            WaterBodyKind::LakeBasin,
            Vec2::splat(-10.0),
            Vec2::splat(10.0),
        ));
        bodies.insert(square_body(
            2,
            WaterBodyKind::RiverSpline,
            Vec2::splat(-1.0),
            Vec2::splat(1.0),
        ));
        assert_eq!(bodies.body_at(Vec2::new(5.0, 0.0)).unwrap().id, WaterBodyId(1));
        assert_eq!(bodies.body_at(Vec2::new(0.5, 0.0)).unwrap().id, WaterBodyId(2));
        assert_eq!(bodies.body_at(Vec2::new(50.0, 0.0)).unwrap().id, WaterBodyId(0));
        assert!(bodies.body_at(Vec2::splat(500.0)).is_none());
    }

    #[test]
    fn exclusion_zones_hide_ocean_inside_depressions() {
        let mut ocean = square_body(0, WaterBodyKind::Ocean, Vec2::splat(-10.0), Vec2::splat(10.0));
        ocean.exclusion_zones.push(OceanExclusionZone::rect(
            Vec2::new(-2.0, -2.0),
            Vec2::new(2.0, 2.0),
        ));
        let mut bodies = WaterBodies::default();
        bodies.insert(ocean);
        assert!(bodies.body_at(Vec2::ZERO).is_none());
        assert!(bodies.body_at(Vec2::new(5.0, 0.0)).is_some());
    }

    #[test]
    fn reflection_sphere_round_trips() {
        let material = WaterBodyMaterial::default()
            .with_reflection_sphere(Vec3::new(1.0, 2.0, 3.0), 25.0);
        let sphere = material.reflection_sphere_state();
        assert!(sphere.is_active());
        assert_eq!(sphere.center, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(sphere.radius, 25.0);
        assert!(!WaterBodyMaterial::default().reflection_sphere_state().is_active());
    }
}
