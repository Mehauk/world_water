use bevy::prelude::*;
use bevy_shader_kit::smoothstep;
use bevy_splines::{SampledSpline, SplineError, SplineSpec};

pub struct FlowGrid {
    pub origin: Vec2,
    pub texel: f32,
    pub width: usize,
    pub height: usize,
    pub flow: Vec<Vec2>,
}

impl FlowGrid {
    pub fn new(origin: Vec2, texel: f32, width: usize, height: usize) -> Self {
        Self {
            origin,
            texel,
            width,
            height,
            flow: vec![Vec2::ZERO; width * height],
        }
    }

    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub fn world_at(&self, x: usize, y: usize) -> Vec2 {
        self.origin
            + vec2((x as f32 + 0.5) * self.texel, (y as f32 + 0.5) * self.texel)
    }

    pub fn cell_at(&self, world: Vec2) -> Option<usize> {
        let at = (world - self.origin) / self.texel;
        if at.x < 0.0 || at.y < 0.0 {
            return None;
        }
        let x = at.x as usize;
        let y = at.y as usize;
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.index(x, y))
    }
}

#[derive(Clone, Debug)]
pub struct FlowBrush {
    pub center: Vec2,
    pub radius: f32,
    pub flow: Vec2,
}

#[derive(Clone, Debug)]
pub struct FlowSpline {
    pub spec: SplineSpec,
    pub width: f32,
    pub speed: Option<f32>,
}

#[derive(Clone, Debug)]
pub enum FlowEdit {
    Brush(FlowBrush),
    Spline(FlowSpline),
}

#[derive(Clone, Debug, Default)]
pub struct FlowEditLayer {
    pub edits: Vec<FlowEdit>,
}

impl FlowEditLayer {
    pub fn brush(&mut self, center: Vec2, radius: f32, flow: Vec2) -> &mut Self {
        self.edits.push(FlowEdit::Brush(FlowBrush {
            center,
            radius,
            flow,
        }));
        self
    }

    pub fn spline(&mut self, spec: SplineSpec, width: f32, speed: Option<f32>) -> &mut Self {
        self.edits.push(FlowEdit::Spline(FlowSpline {
            spec,
            width,
            speed,
        }));
        self
    }

    pub fn apply(&self, grid: &mut FlowGrid) -> Result<(), SplineError> {
        for edit in &self.edits {
            match edit {
                FlowEdit::Brush(brush) => apply_brush(grid, brush),
                FlowEdit::Spline(spline) => apply_spline(grid, spline)?,
            }
        }
        Ok(())
    }
}

fn apply_brush(grid: &mut FlowGrid, brush: &FlowBrush) {
    let reach = brush.radius / grid.texel;
    let centre = (brush.center - grid.origin) / grid.texel - Vec2::splat(0.5);
    let min_x = (centre.x - reach).floor().max(0.0) as usize;
    let min_y = (centre.y - reach).floor().max(0.0) as usize;
    let max_x = ((centre.x + reach).ceil() as usize).min(grid.width.saturating_sub(1));
    let max_y = ((centre.y + reach).ceil() as usize).min(grid.height.saturating_sub(1));
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let distance = grid.world_at(x, y).distance(brush.center);
            let weight = 1.0 - smoothstep(0.0, brush.radius, distance);
            if weight <= 0.0 {
                continue;
            }
            let cell = grid.index(x, y);
            grid.flow[cell] = grid.flow[cell].lerp(brush.flow, weight);
        }
    }
}

fn apply_spline(grid: &mut FlowGrid, spline: &FlowSpline) -> Result<(), SplineError> {
    let sampled = SampledSpline::from_spec(&spline.spec)?;
    let spacing = (spline.width * 0.5).max(grid.texel);
    let points: Vec<Vec2> = sampled
        .sample_uniform(spacing)
        .iter()
        .map(|sample| vec2(sample.position.x, sample.position.z))
        .collect();
    let segments: Vec<(Vec2, Vec2)> = points.windows(2).map(|w| (w[0], w[1])).collect();
    if segments.is_empty() {
        return Ok(());
    }
    let reach = spline.width / grid.texel;
    let mut min = Vec2::splat(f32::MAX);
    let mut max = Vec2::splat(f32::MIN);
    for centre in &points {
        min = min.min(*centre);
        max = max.max(*centre);
    }
    let min_cell = ((min - grid.origin) / grid.texel - Vec2::splat(0.5) - Vec2::splat(reach))
        .floor()
        .max(Vec2::ZERO);
    let max_cell = ((max - grid.origin) / grid.texel - Vec2::splat(0.5) + Vec2::splat(reach))
        .ceil()
        .min(vec2((grid.width - 1) as f32, (grid.height - 1) as f32));
    for y in min_cell.y as usize..=max_cell.y as usize {
        for x in min_cell.x as usize..=max_cell.x as usize {
            let cell = grid.index(x, y);
            let baked = grid.flow[cell];
            let mut best_weight = 0.0;
            let mut best_direction = Vec2::ZERO;
            let world = grid.world_at(x, y);
            for (start, end) in &segments {
                let segment = *end - *start;
                if segment.length_squared() <= 0.0 {
                    continue;
                }
                let along = (world - *start).dot(segment) / segment.length_squared();
                let distance = world.distance(*start + segment * along.clamp(0.0, 1.0));
                let weight = 1.0 - smoothstep(0.0, spline.width, distance);
                if weight > best_weight {
                    best_weight = weight;
                    best_direction = segment.normalize();
                }
            }
            if best_weight <= 0.0 {
                continue;
            }
            let speed = spline.speed.unwrap_or_else(|| baked.length());
            grid.flow[cell] = baked.lerp(best_direction * speed, best_weight);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baked_flow() -> FlowGrid {
        let mut grid = FlowGrid::new(Vec2::ZERO, 1.0, 16, 16);
        grid.flow = vec![Vec2::Y; 16 * 16];
        grid
    }

    #[test]
    fn a_brush_overwrites_flow_inside_its_radius() {
        let mut layer = FlowEditLayer::default();
        layer.brush(vec2(8.5, 8.5), 3.0, Vec2::X);
        let mut grid = baked_flow();
        layer.apply(&mut grid).unwrap();
        assert!(grid.flow[grid.index(8, 8)].x > 0.99);
        assert!(grid.flow[grid.index(14, 8)].y > 0.99, "outside the radius nothing changes");
    }

    #[test]
    fn a_brush_fades_to_the_baked_flow_at_its_edge() {
        let mut layer = FlowEditLayer::default();
        layer.brush(vec2(8.5, 8.5), 3.0, Vec2::X);
        let mut grid = baked_flow();
        layer.apply(&mut grid).unwrap();
        let edge = grid.flow[grid.index(11, 8)];
        assert!(edge.y > 0.9, "the edge must keep the baked flow: {edge}");
    }

    #[test]
    fn a_spline_redirects_flow_along_its_tangent() {
        let spec = SplineSpec::new([
            vec3(2.0, 0.0, 8.5),
            vec3(8.0, 0.0, 8.5),
            vec3(14.0, 0.0, 8.5),
        ]);
        let mut layer = FlowEditLayer::default();
        layer.spline(spec, 2.0, None);
        let mut grid = baked_flow();
        layer.apply(&mut grid).unwrap();
        let on = grid.flow[grid.index(8, 8)];
        assert!(on.x.abs() > 0.9, "flow must follow the spline: {on}");
        assert!(on.y.abs() < 0.1);
        assert!((on.length() - 1.0).abs() < 0.05, "the baked speed survives by default");
    }

    #[test]
    fn a_spline_speed_override_sets_the_magnitude() {
        let spec = SplineSpec::new([
            vec3(2.0, 0.0, 8.5),
            vec3(8.0, 0.0, 8.5),
            vec3(14.0, 0.0, 8.5),
        ]);
        let mut layer = FlowEditLayer::default();
        layer.spline(spec, 2.0, Some(3.0));
        let mut grid = baked_flow();
        layer.apply(&mut grid).unwrap();
        let on = grid.flow[grid.index(8, 8)];
        assert!((on.length() - 3.0).abs() < 0.1, "got {on}");
    }

    #[test]
    fn an_uncompilable_spline_is_reported() {
        let spec = SplineSpec::new([vec3(1.0, 0.0, 1.0)]);
        let mut layer = FlowEditLayer::default();
        layer.spline(spec, 2.0, None);
        let mut grid = baked_flow();
        assert!(layer.apply(&mut grid).is_err());
    }
}
