const QT_MAX_NODES: u32 = 256u;
const QT_PATCH_INDEX_COUNT: u32 = 6144u;
const QT_COUNTER_PATCHES: u32 = 0u;
const QT_COUNTER_OVERFLOW: u32 = 1u;

struct QuadtreeConfig {
    world_size: f32,
    root_size: f32,
    lod_base: f32,
    pad0: f32,
    camera: vec2<f32>,
    max_level: u32,
    node_limit: u32,
    roots_per_axis: u32,
    pad1: f32,
}

struct IndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    first_instance: u32,
    vertex_offset: u32,
}

@group(0) @binding(0)
var<uniform> qt_config: QuadtreeConfig;

@group(0) @binding(1)
var<storage, read_write> qt_patches: array<vec4<f32>>;

@group(0) @binding(2)
var<storage, read_write> qt_counters: array<atomic<u32>>;

@group(0) @binding(3)
var<storage, read_write> qt_args: IndirectArgs;

struct SweDomain {
    origin: vec2<f32>,
    texel_size: f32,
    size: u32,
    node_size: f32,
    nodes_per_axis: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(4)
var swe_height: texture_2d<f32>;

@group(0) @binding(5)
var<storage, read_write> qt_wet_flags: array<u32>;

@group(0) @binding(6)
var<uniform> swe: SweDomain;

var<workgroup> qt_nodes: array<vec4<u32>, 2u * QT_MAX_NODES>;
var<workgroup> qt_frontier_count: atomic<u32>;
var<workgroup> qt_want: array<u32, QT_MAX_NODES>;
var<workgroup> qt_slot_base: array<i32, QT_MAX_NODES>;
var<workgroup> qt_wet_count: atomic<u32>;

fn qt_select_lod(dist: f32, base: f32, max_level: u32) -> u32 {
    let scaled = max(dist / base, 1.0);
    let level = floor(log2(scaled));
    return u32(min(level, f32(max_level)));
}

fn qt_emit_patch(origin: vec2<f32>, size: f32, level: u32) {
    let place = atomicAdd(&qt_counters[QT_COUNTER_PATCHES], 1u);
    if (place < arrayLength(&qt_patches)) {
        qt_patches[place] = vec4<f32>(origin.x, origin.y, size, f32(level));
    }
}

fn qt_node_geometry(node: vec4<u32>) -> vec3<f32> {
    let size = qt_config.root_size / f32(1u << node.z);
    let origin = vec2<f32>(
        -qt_config.world_size * 0.5 + f32(node.x) * size,
        -qt_config.world_size * 0.5 + f32(node.y) * size,
    );
    return vec3<f32>(origin.x, origin.y, size);
}

fn qt_traverse(tid: u32) {
    if (tid == 0u) {
        atomicStore(&qt_counters[QT_COUNTER_PATCHES], 0u);
        atomicStore(&qt_counters[QT_COUNTER_OVERFLOW], 0u);
    }
    workgroupBarrier();
    let roots = qt_config.roots_per_axis * qt_config.roots_per_axis;
    if (roots > QT_MAX_NODES) {
        atomicStore(&qt_counters[QT_COUNTER_OVERFLOW], 1u);
        return;
    }
    if (tid < roots) {
        let rx = tid % qt_config.roots_per_axis;
        let ry = tid / qt_config.roots_per_axis;
        qt_nodes[tid] = vec4<u32>(rx, ry, 0u, 0u);
    }
    if (tid == 0u) {
        atomicStore(&qt_frontier_count, roots);
    }
    workgroupBarrier();
    var parity: u32 = 0u;
    for (var level: u32 = 0u; level <= qt_config.max_level; level = level + 1u) {
        let count = atomicLoad(&qt_frontier_count);
        if (count == 0u) {
            return;
        }
        if (tid < count) {
            let node = qt_nodes[parity * QT_MAX_NODES + tid];
            let geom = qt_node_geometry(node);
            let centre = geom.xy + vec2<f32>(geom.z * 0.5);
            let dist = distance(centre, qt_config.camera);
            let wanted = qt_select_lod(dist, qt_config.lod_base, qt_config.max_level);
            let desired = qt_config.lod_base * f32(1u << min(wanted, qt_config.max_level));
            qt_slot_base[tid] = -2;
            if (geom.z <= desired || node.z == qt_config.max_level) {
                qt_want[tid] = 0u;
            } else {
                qt_want[tid] = 1u;
            }
        }
        workgroupBarrier();
        if (tid == 0u) {
            var acc: u32 = 0u;
            for (var i: u32 = 0u; i < count; i = i + 1u) {
                if (qt_want[i] == 1u) {
                    if (acc + 4u <= QT_MAX_NODES) {
                        qt_slot_base[i] = i32(acc);
                        acc = acc + 4u;
                    } else {
                        qt_slot_base[i] = -1;
                        atomicStore(&qt_counters[QT_COUNTER_OVERFLOW], 1u);
                    }
                }
            }
            atomicStore(&qt_frontier_count, acc);
        }
        workgroupBarrier();
        if (tid < count) {
            let node = qt_nodes[parity * QT_MAX_NODES + tid];
            let base = qt_slot_base[tid];
            if (base >= 0) {
                for (var corner: u32 = 0u; corner < 4u; corner = corner + 1u) {
                    qt_nodes[(1u - parity) * QT_MAX_NODES + u32(base) + corner] = vec4<u32>(
                        node.x * 2u + (corner & 1u),
                        node.y * 2u + (corner >> 1u),
                        node.z + 1u,
                        0u,
                    );
                }
            } else {
                let geom = qt_node_geometry(node);
                qt_emit_patch(geom.xy, geom.z, node.z);
            }
        }
        workgroupBarrier();
        parity = 1u - parity;
    }
}

@compute @workgroup_size(16, 16)
fn cdlod_quadtree(@builtin(local_invocation_index) tid: u32) {
    qt_traverse(tid);
    workgroupBarrier();
    if (tid == 0u) {
        let patches = atomicLoad(&qt_counters[QT_COUNTER_PATCHES]);
        qt_args.index_count = QT_PATCH_INDEX_COUNT;
        qt_args.instance_count = patches;
        qt_args.first_index = 0u;
        qt_args.first_instance = 0u;
        qt_args.vertex_offset = 0u;
    }
}

@compute @workgroup_size(64)
fn qt_count_wet(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    if (tid == 0u) {
        atomicStore(&qt_wet_count, 0u);
    }
    workgroupBarrier();
    let lo = vec2<i32>(
        i32(floor((f32(wg.x) * swe.node_size - swe.origin.x) / swe.texel_size)),
        i32(floor((f32(wg.y) * swe.node_size - swe.origin.y) / swe.texel_size)),
    );
    let hi = vec2<i32>(
        i32(ceil(((f32(wg.x) + 1.0) * swe.node_size - swe.origin.x) / swe.texel_size)),
        i32(ceil(((f32(wg.y) + 1.0) * swe.node_size - swe.origin.y) / swe.texel_size)),
    );
    let span_x = max(hi.x - lo.x, 0);
    let span_y = max(hi.y - lo.y, 0);
    let total = u32(span_x * span_y);
    for (var i: u32 = tid; i < total; i = i + 64u) {
        let texel = vec2<i32>(lo.x + i32(i % u32(span_x)), lo.y + i32(i / u32(span_x)));
        if (textureLoad(swe_height, texel, 0).r > 0.0) {
            atomicAdd(&qt_wet_count, 1u);
        }
    }
    workgroupBarrier();
    if (tid == 0u) {
        let index = wg.y * swe.nodes_per_axis + wg.x;
        if (index < arrayLength(&qt_wet_flags)) {
            qt_wet_flags[index] = select(0u, 1u, atomicLoad(&qt_wet_count) > 0u);
        }
    }
}
