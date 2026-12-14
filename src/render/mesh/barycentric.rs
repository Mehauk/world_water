use bevy::prelude::*;

pub const SUBD_M0: [[f32; 3]; 3] = [
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.0],
];

pub const SUBD_M1: [[f32; 3]; 3] = [
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.5, 0.5, 0.0],
];

pub fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub fn subd_key_matrix(key: u32) -> [[f32; 3]; 3] {
    let bits = 32 - key.leading_zeros() - 1;
    let mut matrix = [
        [1.0f32, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    for index in (0..bits).rev() {
        let bit = (key >> index) & 1;
        matrix = mat3_mul(matrix, if bit == 0 { SUBD_M0 } else { SUBD_M1 });
    }
    matrix
}

pub fn subd_vertex_positions(key: u32, triangle: [Vec3; 3]) -> [Vec3; 3] {
    let matrix = subd_key_matrix(key);
    let mut out = [Vec3::ZERO; 3];
    for (row, out) in out.iter_mut().enumerate() {
        *out = triangle[0] * matrix[row][0] + triangle[1] * matrix[row][1] + triangle[2] * matrix[row][2];
    }
    out
}

pub fn mat3_det(m: [[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_triangle() -> [Vec3; 3] {
        [Vec3::ZERO, Vec3::X, Vec3::Y]
    }

    #[test]
    fn children_partition_the_parent() {
        let parent = unit_triangle();
        let child0 = subd_vertex_positions(0b10, parent);
        let child1 = subd_vertex_positions(0b11, parent);
        assert_eq!(child0[0], parent[2]);
        assert_eq!(child0[1], parent[0]);
        assert_eq!(child0[2], vec3(0.5, 0.0, 0.0));
        assert_eq!(child1[0], parent[1]);
        assert_eq!(child1[1], parent[2]);
        assert_eq!(child1[2], vec3(0.5, 0.0, 0.0));
        let area_parent = mat3_det([
            [parent[0].x, parent[0].y, 1.0],
            [parent[1].x, parent[1].y, 1.0],
            [parent[2].x, parent[2].y, 1.0],
        ]) * 0.5;
        let area0 = mat3_det([
            [child0[0].x, child0[0].y, 1.0],
            [child0[1].x, child0[1].y, 1.0],
            [child0[2].x, child0[2].y, 1.0],
        ]) * 0.5;
        let area1 = mat3_det([
            [child1[0].x, child1[0].y, 1.0],
            [child1[1].x, child1[1].y, 1.0],
            [child1[2].x, child1[2].y, 1.0],
        ]) * 0.5;
        assert!((area_parent - (area0 + area1)).abs() < 1.0e-6);
    }

    #[test]
    fn key_matrix_composition_follows_the_slide_order() {
        let m0100 = subd_key_matrix(0b10100);
        let expected = mat3_mul(mat3_mul(mat3_mul(SUBD_M0, SUBD_M1), SUBD_M0), SUBD_M0);
        for i in 0..3 {
            for j in 0..3 {
                assert!((m0100[i][j] - expected[i][j]).abs() < 1.0e-6);
            }
        }
    }

    #[test]
    fn matrices_are_affine_and_half_area() {
        for matrix in [SUBD_M0, SUBD_M1] {
            for row in matrix {
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
            }
            assert!((mat3_det(matrix).abs() - 0.5).abs() < 1.0e-6);
        }
    }

    fn aspect(triangle: [Vec3; 3]) -> f32 {
        let edges = [
            triangle[0].distance(triangle[1]),
            triangle[1].distance(triangle[2]),
            triangle[2].distance(triangle[0]),
        ];
        edges.into_iter().fold(0.0f32, f32::max) / edges.into_iter().fold(f32::MAX, f32::min)
    }

    #[test]
    fn deep_children_keep_aspect_ratio() {
        let roots = [
            [vec3(0.0, 0.0, 0.0), vec3(2.0, 0.0, 0.0), vec3(1.0, 0.0, 1.0)],
            [vec3(0.0, 0.0, 0.0), vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0)],
            [vec3(0.0, 0.0, 0.0), vec3(2.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0)],
        ];
        for root in roots {
            for key in (0x1_0000..0x2_0000).step_by(1024) {
                let ratio = aspect(subd_vertex_positions(key, root));
                assert!(ratio < 4.0, "key {key:x} aspect {ratio}");
            }
        }
    }

    #[test]
    fn deep_keys_stay_inside_the_parent() {
        let parent = [
            vec3(0.0, 0.0, 0.0),
            vec3(4.0, 0.0, 0.0),
            vec3(0.0, 4.0, 0.0),
        ];
        for key in 0b1000..0b10000 {
            let child = subd_vertex_positions(key, parent);
            for point in child {
                assert!(point.x >= -1.0e-5 && point.y >= -1.0e-5);
                assert!(point.x + point.y <= 4.0 + 1.0e-5);
            }
        }
    }
}
