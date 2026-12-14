const SUBD_SORT_THREADS: u32 = 64u;
const SUBD_SORT_BUCKETS: u32 = 2048u;
const SUBD_SORT_DIGIT_BITS: u32 = 11u;
const SUBD_SORT_MAX_ITEMS: u32 = 32768u;
const SUBD_SORT_MAX_WORKGROUPS: u32 = SUBD_SORT_MAX_ITEMS / SUBD_SORT_THREADS;
const SUBD_SORT_NO_ITEM: u32 = 0xFFFFFFFFu;

struct SubdSortUniform {
    count: u32,
    workgroups: u32,
    digit_pass: u32,
    pad0: u32,
}

@group(0) @binding(0)
var<uniform> subd_sort: SubdSortUniform;

@group(0) @binding(1)
var<storage, read_write> subd_sort_keys: array<u32>;

@group(0) @binding(2)
var<storage, read_write> subd_sort_out: array<u32>;

@group(0) @binding(3)
var<storage, read_write> subd_sort_hist: array<u32>;

@group(0) @binding(4)
var<storage, read_write> subd_sort_offsets: array<u32>;

@group(0) @binding(5)
var<storage, read_write> subd_sort_bases: array<u32>;

var<workgroup> subd_wg_hist: array<atomic<u32>, 2048>;
var<workgroup> subd_wg_digits: array<u32, 64>;
var<workgroup> subd_wg_scan: array<u32, 2048>;
var<workgroup> subd_wg_scan_blocks: array<u32, 64>;

fn subd_sort_digit(key: u32) -> u32 {
    return (key >> (subd_sort.digit_pass * SUBD_SORT_DIGIT_BITS)) & 0x7FFu;
}

fn subd_sort_load(wg: u32, tid: u32) -> u32 {
    for (var b = tid; b < SUBD_SORT_BUCKETS; b += SUBD_SORT_THREADS) {
        atomicStore(&subd_wg_hist[b], 0u);
    }
    let item = wg * SUBD_SORT_THREADS + tid;
    var digit: u32 = SUBD_SORT_NO_ITEM;
    if (item < subd_sort.count) {
        digit = subd_sort_digit(subd_sort_keys[item]);
    }
    subd_wg_digits[tid] = digit;
    workgroupBarrier();
    if (digit != SUBD_SORT_NO_ITEM) {
        atomicAdd(&subd_wg_hist[digit], 1u);
    }
    workgroupBarrier();
    return digit;
}

fn subd_scan_block_sums(tid: u32, own: u32) -> u32 {
    subd_wg_scan_blocks[tid] = own;
    workgroupBarrier();
    for (var d: u32 = 1u; d < SUBD_SORT_THREADS; d = d * 2u) {
        var add = 0u;
        if (tid >= d) {
            add = subd_wg_scan_blocks[tid - d];
        }
        workgroupBarrier();
        if (tid >= d) {
            subd_wg_scan_blocks[tid] = subd_wg_scan_blocks[tid] + add;
        }
        workgroupBarrier();
    }
    return subd_wg_scan_blocks[tid] - own;
}

fn subd_blocked_scan(tid: u32, per_thread: u32) -> u32 {
    let base = tid * per_thread;
    var own = 0u;
    for (var k: u32 = 0u; k < per_thread; k = k + 1u) {
        let i = base + k;
        let value = subd_wg_scan[i];
        subd_wg_scan[i] = own;
        own = own + value;
    }
    return subd_scan_block_sums(tid, own);
}

@compute @workgroup_size(64)
fn subd_sort_histogram(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    subd_sort_load(wg.x, tid);
    for (var b = tid; b < SUBD_SORT_BUCKETS; b += SUBD_SORT_THREADS) {
        subd_sort_hist[wg.x * SUBD_SORT_BUCKETS + b] = atomicLoad(&subd_wg_hist[b]);
    }
}

@compute @workgroup_size(64)
fn subd_sort_column_scan(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let bucket = wg.x;
    let columns = min(subd_sort.workgroups, SUBD_SORT_MAX_WORKGROUPS);
    for (var i: u32 = tid; i < SUBD_SORT_MAX_WORKGROUPS; i = i + SUBD_SORT_THREADS) {
        var value = 0u;
        if (i < columns) {
            value = subd_sort_hist[i * SUBD_SORT_BUCKETS + bucket];
        }
        subd_wg_scan[i] = value;
    }
    workgroupBarrier();
    let per_thread = SUBD_SORT_MAX_WORKGROUPS / SUBD_SORT_THREADS;
    let block_prefix = subd_blocked_scan(tid, per_thread);
    let base = tid * per_thread;
    for (var k: u32 = 0u; k < per_thread; k = k + 1u) {
        let i = base + k;
        if (i < columns) {
            subd_sort_offsets[i * SUBD_SORT_BUCKETS + bucket] = block_prefix + subd_wg_scan[i];
        }
    }
    if (tid == SUBD_SORT_THREADS - 1u) {
        subd_sort_bases[bucket] = subd_wg_scan_blocks[SUBD_SORT_THREADS - 1u];
    }
}

@compute @workgroup_size(64)
fn subd_sort_base_scan(@builtin(local_invocation_index) tid: u32) {
    for (var i: u32 = tid; i < SUBD_SORT_BUCKETS; i = i + SUBD_SORT_THREADS) {
        subd_wg_scan[i] = subd_sort_bases[i];
    }
    workgroupBarrier();
    let per_thread = SUBD_SORT_BUCKETS / SUBD_SORT_THREADS;
    let block_prefix = subd_blocked_scan(tid, per_thread);
    let base = tid * per_thread;
    for (var k: u32 = 0u; k < per_thread; k = k + 1u) {
        subd_wg_scan[base + k] = block_prefix + subd_wg_scan[base + k];
    }
    workgroupBarrier();
    for (var i: u32 = tid; i < SUBD_SORT_BUCKETS; i = i + SUBD_SORT_THREADS) {
        subd_sort_bases[i] = subd_wg_scan[i];
    }
}

@compute @workgroup_size(64)
fn subd_sort_scatter(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let digit = subd_sort_load(wg.x, tid);
    if (digit == SUBD_SORT_NO_ITEM) {
        return;
    }
    var rank: u32 = 0u;
    for (var other: u32 = 0u; other < tid; other = other + 1u) {
        rank = rank + select(0u, 1u, subd_wg_digits[other] == digit);
    }
    let position =
        subd_sort_bases[digit] + subd_sort_offsets[wg.x * SUBD_SORT_BUCKETS + digit] + rank;
    subd_sort_out[position] = subd_sort_keys[wg.x * SUBD_SORT_THREADS + tid];
}
