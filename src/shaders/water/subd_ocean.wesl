const SUBD_MAX_LEVEL: u32 = 20u;
const SUBD_ROOT_KEY: u32 = 1u;
const SUBD_OP_MERGE: u32 = 0u;
const SUBD_OP_SUBDIVIDE: u32 = 1u;
const SUBD_OP_KEEP: u32 = 2u;

struct SubdUniform {
    count: u32,
    max_level: u32,
    pad0: u32,
    pad1: u32,
}

struct SubdMat {
    rows: array<vec3<f32>, 3>,
}

@group(0) @binding(0)
var<uniform> subd: SubdUniform;

@group(0) @binding(1)
var<storage, read> subd_keys: array<u32>;

@group(0) @binding(2)
var<storage, read> subd_ops: array<u32>;

@group(0) @binding(3)
var<storage, read_write> subd_next: array<u32>;

@group(0) @binding(4)
var<storage, read_write> subd_next_count: atomic<u32>;

fn subd_level(key: u32) -> u32 {
    return u32(firstLeadingBit(key));
}

fn subd_parent(key: u32) -> u32 {
    return key >> 1u;
}

fn subd_sibling(key: u32) -> u32 {
    return key ^ 1u;
}

fn subd_sibling_merges(index: u32, key: u32) -> bool {
    let mate = select(index + 1u, index - 1u, (key & 1u) != 0u);
    if (mate >= subd.count) {
        return false;
    }
    return subd_keys[mate] == subd_sibling(key) && subd_ops[mate] == SUBD_OP_MERGE;
}

fn subd_emit(key: u32) {
    let slot = atomicAdd(&subd_next_count, 1u);
    if (slot < arrayLength(&subd_next)) {
        subd_next[slot] = key;
    }
}

@compute @workgroup_size(64)
fn subd_ocean(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= subd.count) {
        return;
    }
    let key = subd_keys[index];
    var op = subd_ops[index];
    if (op == SUBD_OP_MERGE && subd_level(key) > 0u && !subd_sibling_merges(index, key)) {
        op = SUBD_OP_KEEP;
    }
    if (op == SUBD_OP_MERGE) {
        if ((key & 1u) == 0u) {
            subd_emit(subd_parent(key));
        }
    } else if (op == SUBD_OP_SUBDIVIDE) {
        if (subd_level(key) < min(subd.max_level, SUBD_MAX_LEVEL)) {
            subd_emit(key << 1u);
            subd_emit((key << 1u) | 1u);
        } else {
            subd_emit(key);
        }
    } else {
        subd_emit(key);
    }
}

const SUBD_M0: SubdMat = SubdMat(array<vec3<f32>, 3>(
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(0.5, 0.5, 0.0),
));

const SUBD_M1: SubdMat = SubdMat(array<vec3<f32>, 3>(
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(0.5, 0.5, 0.0),
));

fn subd_identity() -> SubdMat {
    return SubdMat(array<vec3<f32>, 3>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0),
    ));
}

fn subd_mat_column(m: SubdMat, j: u32) -> vec3<f32> {
    return vec3<f32>(m.rows[0][j], m.rows[1][j], m.rows[2][j]);
}

fn subd_mat_mul(a: SubdMat, b: SubdMat) -> SubdMat {
    var out = subd_identity();
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        out.rows[i] = vec3<f32>(
            dot(a.rows[i], subd_mat_column(b, 0u)),
            dot(a.rows[i], subd_mat_column(b, 1u)),
            dot(a.rows[i], subd_mat_column(b, 2u)),
        );
    }
    return out;
}

fn subd_key_matrix(key: u32) -> SubdMat {
    let bits = u32(firstLeadingBit(key));
    var matrix = subd_identity();
    for (var index: u32 = 0u; index < bits; index = index + 1u) {
        let shift = bits - 1u - index;
        let bit = (key >> shift) & 1u;
        if (bit == 0u) {
            matrix = subd_mat_mul(matrix, SUBD_M0);
        } else {
            matrix = subd_mat_mul(matrix, SUBD_M1);
        }
    }
    return matrix;
}

fn subd_corner_position(key: u32, corner: u32, v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>) -> vec3<f32> {
    let row = subd_key_matrix(key).rows[corner];
    return v0 * row.x + v1 * row.y + v2 * row.z;
}
