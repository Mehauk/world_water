use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

use crate::ocean::{SeaState, SeaViewer};

#[derive(Component)]
pub struct Sea;

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeaRing(pub u32);

#[derive(Component)]
pub(crate) struct SeaRingHole {
    pub(crate) variants: [Handle<Mesh>; HOLE_VARIANTS],
    pub(crate) offset: IVec2,
}

const CLIPMAP_BASE_STEP: f32 = 0.5;
pub(crate) const CLIPMAP_RING_CELLS: u32 = 64;
pub(crate) const CLIPMAP_RINGS: u32 = 9;
const CLIPMAP_HOLE: u32 = CLIPMAP_RING_CELLS / 4;
pub(crate) const HOLE_SHIFT: i32 = 1;
pub(crate) const HOLE_AXES: i32 = 2 * HOLE_SHIFT + 1;
pub(crate) const HOLE_VARIANTS: usize = (HOLE_AXES * HOLE_AXES) as usize;

pub(crate) fn ring_step(ring: u32) -> f32 {
    CLIPMAP_BASE_STEP * (1u32 << ring) as f32
}

fn ring_snap(ring: u32) -> f32 {
    2.0 * ring_step(ring)
}

fn snap_to_grid(translation: Vec2, grid: f32) -> Vec2 {
    (translation / grid).round() * grid
}

fn hole_span(off: i32) -> (i32, i32) {
    let half = CLIPMAP_RING_CELLS as i32 / 2;
    (
        half - CLIPMAP_HOLE as i32 + off,
        half + CLIPMAP_HOLE as i32 + off,
    )
}

fn hole_axis(cells: f32) -> i32 {
    cells.round().clamp(-HOLE_SHIFT as f32, HOLE_SHIFT as f32) as i32
}

pub(crate) fn hole_variant(offset: IVec2) -> usize {
    (offset.x + HOLE_SHIFT + HOLE_AXES * (offset.y + HOLE_SHIFT)) as usize
}

fn ring_centres(at: Vec2) -> [Vec2; CLIPMAP_RINGS as usize] {
    std::array::from_fn(|ring| snap_to_grid(at, ring_snap(ring as u32)))
}

fn ring_hole_offset(centres: &[Vec2; CLIPMAP_RINGS as usize], ring: u32) -> IVec2 {
    if ring == 0 {
        return IVec2::ZERO;
    }
    let step = ring_step(ring);
    let delta = centres[(ring - 1) as usize] - centres[ring as usize];
    IVec2::new(hole_axis(delta.x / step), hole_axis(delta.y / step))
}

pub(crate) fn build_water_clipmap_ring(ring: u32, offset: IVec2) -> Mesh {
    let side = CLIPMAP_RING_CELLS + 1;
    let half_cells = CLIPMAP_RING_CELLS / 2;
    let step = ring_step(ring);
    let mut positions: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut steps: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for j in 0..side {
        for i in 0..side {
            positions.push([
                (i as f32 - half_cells as f32) * step,
                0.0,
                (j as f32 - half_cells as f32) * step,
            ]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([
                i as f32 / CLIPMAP_RING_CELLS as f32,
                j as f32 / CLIPMAP_RING_CELLS as f32,
            ]);
            steps.push([step, 0.0]);
        }
    }
    let vertex = |i: u32, j: u32| -> u32 { j * side + i };
    let quad = |indices: &mut Vec<u32>, i: u32, j: u32| {
        indices.extend_from_slice(&[
            vertex(i, j),
            vertex(i, j + 1),
            vertex(i + 1, j + 1),
            vertex(i, j),
            vertex(i + 1, j + 1),
            vertex(i + 1, j),
        ]);
    };
    let stitched = ring + 1 < CLIPMAP_RINGS;
    let last = CLIPMAP_RING_CELLS - 1;
    let (near_x, far_x) = hole_span(offset.x);
    let (near_z, far_z) = hole_span(offset.y);
    let in_hole = |i: u32, j: u32| {
        ring > 0
            && (i as i32) >= near_x
            && (i as i32) < far_x
            && (j as i32) >= near_z
            && (j as i32) < far_z
    };
    for j in 0..CLIPMAP_RING_CELLS {
        for i in 0..CLIPMAP_RING_CELLS {
            if in_hole(i, j) {
                continue;
            }
            let on_border = i == 0 || i == last || j == 0 || j == last;
            if !stitched || !on_border {
                quad(&mut indices, i, j);
            }
        }
    }
    if stitched {
        stitch_ring_border(&mut indices, &vertex, last);
    }
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, normals);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, steps);
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn stitch_ring_border(indices: &mut Vec<u32>, vertex: &impl Fn(u32, u32) -> u32, last: u32) {
    for t in (0..CLIPMAP_RING_CELLS).step_by(2) {
        let near = t == 0;
        let far = t == last - 1;
        let (a, b, c) = (vertex(0, t), vertex(0, t + 2), vertex(1, t + 1));
        indices.extend_from_slice(&[a, b, c]);
        if !near {
            indices.extend_from_slice(&[a, c, vertex(1, t)]);
        }
        if !far {
            indices.extend_from_slice(&[b, vertex(1, t + 2), c]);
        }
        let (a, b, c) = (vertex(last + 1, t), vertex(last + 1, t + 2), vertex(last, t + 1));
        indices.extend_from_slice(&[a, c, b]);
        if !near {
            indices.extend_from_slice(&[a, vertex(last, t), c]);
        }
        if !far {
            indices.extend_from_slice(&[b, c, vertex(last, t + 2)]);
        }
        let (a, b, c) = (vertex(t, 0), vertex(t + 2, 0), vertex(t + 1, 1));
        indices.extend_from_slice(&[a, c, b]);
        if !near {
            indices.extend_from_slice(&[a, vertex(t, 1), c]);
        }
        if !far {
            indices.extend_from_slice(&[b, c, vertex(t + 2, 1)]);
        }
        let (a, b, c) = (vertex(t, last + 1), vertex(t + 2, last + 1), vertex(t + 1, last));
        indices.extend_from_slice(&[a, b, c]);
        if !near {
            indices.extend_from_slice(&[a, c, vertex(t, last)]);
        }
        if !far {
            indices.extend_from_slice(&[b, vertex(t + 2, last), c]);
        }
    }
}

pub(crate) fn sync_water_clipmap(
    viewer: Res<SeaViewer>,
    sea_state: Res<SeaState>,
    mut sea: Query<(&SeaRing, &mut Transform)>,
) {
    let at = Vec2::new(viewer.position.x, viewer.position.z);
    let centres = ring_centres(at);
    for (ring, mut transform) in &mut sea {
        let Some(&centre) = centres.get(ring.0 as usize) else {
            continue;
        };
        transform.translation = Vec3::new(centre.x, sea_state.sea_level, centre.y);
    }
}

pub(crate) fn align_sea_ring_holes(
    viewer: Res<SeaViewer>,
    mut holes: Query<(&SeaRing, &mut SeaRingHole, &mut Mesh3d)>,
) {
    let at = Vec2::new(viewer.position.x, viewer.position.z);
    let centres = ring_centres(at);
    for (ring, mut hole, mut mesh) in &mut holes {
        let offset = ring_hole_offset(&centres, ring.0);
        if offset == hole.offset {
            continue;
        }
        hole.offset = offset;
        mesh.0 = hole.variants[hole_variant(offset)].clone();
    }
}
pub mod barycentric;
pub mod cdlod;
pub mod quadtree;
pub mod screen_space;
pub mod subdivision;

pub use cdlod::{
    CdlodPatch, cdlod_lod_distances, cdlod_morph_vertex, cdlod_patch_mesh, cdlod_select_lod,
};
pub use quadtree::{
    QuadtreeConfig, QuadtreeOutput, QuadtreeUniform, SweDomainUniform, quadtree_traverse,
};
pub use subdivision::{
    SUBD_MAX_LEVEL, SUBD_ROOT_KEY, SubdOp, subd_apply, subd_area_mass, subd_children, subd_level,
    subd_op_code, subd_parent, subd_prefix_sort, subd_sibling, subd_sort,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ocean::{SeaState, SeaViewer};

    #[test]
    fn the_clipmap_follows_the_viewer() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState {
                sea_level: -0.25,
                ..default()
            })
            .insert_resource(SeaViewer {
                position: Vec3::new(13.0, 4.0, -7.0),
            })
            .add_systems(Update, sync_water_clipmap);
        let sea = app
            .world_mut()
            .spawn((Sea, SeaRing(0), Transform::default()))
            .id();
        app.update();
        let transform = app.world().get::<Transform>(sea).unwrap();
        assert_eq!(transform.translation, Vec3::new(13.0, -0.25, -7.0));
    }

    #[test]
    fn every_ring_lands_on_its_own_grid() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState {
                sea_level: -0.25,
                ..default()
            })
            .insert_resource(SeaViewer {
                position: Vec3::new(13.3, 4.0, -7.4),
            })
            .add_systems(Update, sync_water_clipmap);
        let rings: Vec<(u32, Entity)> = (0..CLIPMAP_RINGS)
            .map(|ring| {
                let entity = app
                    .world_mut()
                    .spawn((Sea, SeaRing(ring), Transform::default()))
                    .id();
                (ring, entity)
            })
            .collect();
        app.update();
        for (ring, entity) in rings {
            let translation = app.world().get::<Transform>(entity).unwrap().translation;
            assert_eq!(translation.y, -0.25);
            let step = ring_step(ring);
            for axis in [translation.x, translation.z] {
                let cells = axis / step;
                assert!(
                    (cells - cells.round()).abs() < 1.0e-3,
                    "ring {ring} left its own {step} m grid at {axis}"
                );
            }
        }
    }

    #[test]
    fn every_ring_center_locks_to_its_own_grid() {
        for ring in 0..CLIPMAP_RINGS {
            let grid = ring_snap(ring);
            let step = ring_step(ring);
            assert_eq!(grid % step, 0.0, "ring {ring} must snap on whole cells");
            for probe in 0..64 {
                let raw = Vec2::new(probe as f32 * 0.37 - 11.8, probe as f32 * -0.53 + 7.4);
                let snapped = snap_to_grid(raw, grid);
                assert_eq!(snapped.x % grid, 0.0);
                assert_eq!(snapped.y % grid, 0.0);
                assert_eq!(snapped.x % step, 0.0);
                assert_eq!(snapped.y % step, 0.0);
                assert!((snapped.x - raw.x).abs() <= grid * 0.5 + 1.0e-4);
                assert!((snapped.y - raw.y).abs() <= grid * 0.5 + 1.0e-4);
            }
        }
    }

    fn coord(v: Vec2, axis: usize) -> f32 {
        if axis == 0 {
            v.x
        } else {
            v.y
        }
    }

    fn shift(o: IVec2, axis: usize) -> i32 {
        if axis == 0 {
            o.x
        } else {
            o.y
        }
    }

    fn outer_edge(ring: u32) -> f32 {
        CLIPMAP_RING_CELLS as f32 * 0.5 * ring_step(ring)
    }

    fn hole_edge(ring: u32, off: i32, direction: f32) -> f32 {
        let (near, far) = hole_span(off);
        let cell = if direction > 0.0 { far } else { near };
        (cell - CLIPMAP_RING_CELLS as i32 / 2) as f32 * ring_step(ring)
    }

    fn edge_line(
        mesh: &Mesh,
        unit: f32,
        axis: usize,
        line: i32,
        other: usize,
        span: (i32, i32),
        shift: (i32, i32),
    ) -> std::collections::BTreeSet<i32> {
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let used: std::collections::BTreeSet<usize> = mesh.indices().unwrap().iter().collect();
        let axis_of = |a: usize| if a == 0 { 0 } else { 2 };
        let key = |p: [f32; 3], a: usize| {
            (p[axis_of(a)] / unit).round() as i32 + if a == 0 { shift.0 } else { shift.1 }
        };
        used.iter()
            .filter_map(|k| {
                let p = positions[*k];
                (key(p, axis) == line && (span.0..=span.1).contains(&key(p, other)))
                    .then(|| key(p, other))
            })
            .collect()
    }

    #[test]
    fn the_clipmap_tiles_the_world_without_gaps_or_overlap() {
        for probe in 0..64 {
            let at = Vec2::new(probe as f32 * 1.31 - 20.0, probe as f32 * -0.77 + 13.0);
            let centres = ring_centres(at);
            for axis in 0..2 {
                for direction in [1.0f32, -1.0] {
                    let mut reached = coord(centres[0], axis) + direction * outer_edge(0);
                    for ring in 1..CLIPMAP_RINGS {
                        let centre = coord(centres[ring as usize], axis);
                        let off = shift(ring_hole_offset(&centres, ring), axis);
                        let inner = centre + hole_edge(ring, off, direction);
                        assert!(
                            (inner - reached).abs() <= 1.0e-3,
                            "ring {ring} starts at {inner} where the finer ring ends at {reached} \
                             (axis {axis}, heading {direction})"
                        );
                        reached = centre + direction * outer_edge(ring);
                    }
                }
            }
        }
    }

    #[test]
    fn ring_holes_meet_the_finer_ring_vertex_for_vertex() {
        let half = CLIPMAP_RING_CELLS as i32 / 2;
        for ring in 1..CLIPMAP_RINGS {
            let unit = ring_step(ring - 1);
            let fine = build_water_clipmap_ring(ring - 1, IVec2::ZERO);
            for ox in -HOLE_SHIFT..=HOLE_SHIFT {
                for oz in -HOLE_SHIFT..=HOLE_SHIFT {
                    let offset = IVec2::new(ox, oz);
                    let coarse = build_water_clipmap_ring(ring, offset);
                    let (near_x, far_x) = hole_span(ox);
                    let (near_z, far_z) = hole_span(oz);
                    let faces = [
                        (0usize, 1usize, far_x, half, near_z, far_z, 2 * ox),
                        (0usize, 1usize, near_x, -half, near_z, far_z, 2 * ox),
                        (1usize, 0usize, far_z, half, near_x, far_x, 2 * oz),
                        (1usize, 0usize, near_z, -half, near_x, far_x, 2 * oz),
                    ];
                    for (axis, other, coarse_cell, fine_cell, from, to, along) in faces {
                        let span = ((from - half) * 2, (to - half) * 2);
                        let coarse_edge =
                            edge_line(&coarse, unit, axis, (coarse_cell - half) * 2, other, span, (0, 0));
                        let fine_edge = edge_line(
                            &fine,
                            unit,
                            axis,
                            fine_cell + along,
                            other,
                            span,
                            (2 * ox, 2 * oz),
                        );
                        assert_eq!(
                            coarse_edge, fine_edge,
                            "ring {ring} with hole {offset:?} does not butt against ring {}",
                            ring - 1
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_hole_variant_cuts_the_same_hole() {
        for ring in 1..CLIPMAP_RINGS {
            let counts: Vec<usize> = (-HOLE_SHIFT..=HOLE_SHIFT)
                .flat_map(|ox| (-HOLE_SHIFT..=HOLE_SHIFT).map(move |oz| (ox, oz)))
                .map(|(ox, oz)| build_water_clipmap_ring(ring, IVec2::new(ox, oz)))
                .map(|mesh| mesh.indices().unwrap().iter().count())
                .collect();
            assert!(
                counts.windows(2).all(|pair| pair[0] == pair[1]),
                "ring {ring} hole variants disagree on size"
            );
        }
    }

    #[test]
    fn hole_offsets_land_exactly_on_the_finer_ring() {
        for probe in 0..256 {
            let at = Vec2::new(probe as f32 * 0.37 - 40.0, probe as f32 * -0.53 + 25.0);
            let centres = ring_centres(at);
            for ring in 1..CLIPMAP_RINGS {
                let step = ring_step(ring);
                let exact = (centres[(ring - 1) as usize] - centres[ring as usize]) / step;
                for axis in [exact.x, exact.y] {
                    assert!(
                        (axis - axis.round()).abs() < 1.0e-3,
                        "ring {ring} centre gap {axis} cells is off the grid"
                    );
                    assert!(
                        axis.abs() <= 1.0 + 1.0e-3,
                        "ring {ring} centre gap {axis} cells is out of reach"
                    );
                }
                let offset = ring_hole_offset(&centres, ring);
                assert_eq!(offset, IVec2::new(exact.x.round() as i32, exact.y.round() as i32));
            }
        }
    }

    #[test]
    fn ring_holes_track_the_finer_ring_as_the_viewer_moves() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(SeaState::default())
            .init_resource::<SeaViewer>()
            .add_systems(Update, (sync_water_clipmap, align_sea_ring_holes));
        let mut meshes = Assets::<Mesh>::default();
        let variants: [Handle<Mesh>; HOLE_VARIANTS] = std::array::from_fn(|index| {
            let offset = IVec2::new(
                index as i32 % HOLE_AXES - HOLE_SHIFT,
                index as i32 / HOLE_AXES - HOLE_SHIFT,
            );
            meshes.add(build_water_clipmap_ring(1, offset))
        });
        let centred = variants[hole_variant(IVec2::ZERO)].clone();
        let entity = app
            .world_mut()
            .spawn((
                Sea,
                SeaRing(1),
                Transform::default(),
                Mesh3d(centred.clone()),
                SeaRingHole {
                    variants,
                    offset: IVec2::ZERO,
                },
            ))
            .id();
        let mut swapped = 0;
        let mut previous = centred;
        for probe in 0..48 {
            let at = Vec3::new(probe as f32 * 0.7 - 8.0, 0.0, probe as f32 * -0.4 + 5.0);
            *app.world_mut().resource_mut::<SeaViewer>() = SeaViewer { position: at };
            app.update();
            let centres = ring_centres(Vec2::new(at.x, at.z));
            let want = ring_hole_offset(&centres, 1);
            let hole = app.world().get::<SeaRingHole>(entity).unwrap();
            assert_eq!(hole.offset, want, "viewer at {at} left the hole behind");
            let mesh = app.world().get::<Mesh3d>(entity).unwrap().0.clone();
            assert_eq!(mesh, hole.variants[hole_variant(want)]);
            if mesh != previous {
                swapped += 1;
                previous = mesh;
            }
        }
        assert!(swapped > 1, "the hole never moved as the viewer walked");
    }

    #[test]
    fn every_ring_triangle_faces_up() {
        for ring in 0..CLIPMAP_RINGS {
            let mesh = build_water_clipmap_ring(ring, IVec2::ZERO);
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap();
            let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
            assert!(!indices.is_empty(), "ring {ring} is empty");
            for tri in indices.chunks(3) {
                let a = Vec3::from(positions[tri[0]]);
                let b = Vec3::from(positions[tri[1]]);
                let c = Vec3::from(positions[tri[2]]);
                assert!(
                    (b - a).cross(c - a).y > 0.0,
                    "ring {ring} has a flipped triangle"
                );
            }
        }
    }

    #[test]
    fn ring_boundaries_share_the_coarse_grid() {
        for ring in 0..CLIPMAP_RINGS - 1 {
            let coarse_step = ring_step(ring + 1);
            let mesh = build_water_clipmap_ring(ring, IVec2::ZERO);
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap();
            let used: std::collections::BTreeSet<usize> = mesh.indices().unwrap().iter().collect();
            let outer = used
                .iter()
                .map(|k| positions[*k][0].abs())
                .fold(0.0f32, f32::max);
            let mut border = 0;
            for k in &used {
                let p = positions[*k];
                if p[0].abs() != outer {
                    continue;
                }
                border += 1;
                let cells = p[2] / coarse_step;
                assert!(
                    (cells - cells.round()).abs() < 1.0e-3,
                    "ring {ring} border at {} misses the {coarse_step} m grid",
                    p[2]
                );
            }
            assert!(border > 8, "ring {ring} has no stitched border");
        }
    }
}
