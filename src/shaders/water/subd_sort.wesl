const SUBD_SORT_THREADS: u32 = 64u;
const SUBD_SORT_BUCKETS: u32 = 2048u;
const SUBD_SORT_DIGIT_BITS: u32 = 11u;
const SUBD_SORT_MAX_ITEMS: u32 = 32768u;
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
    if (tid != 0u) {
        return;
    }
    let bucket = wg.x;
    var running: u32 = 0u;
    for (var w: u32 = 0u; w < subd_sort.workgroups; w = w + 1u) {
        let value = subd_sort_hist[w * SUBD_SORT_BUCKETS + bucket];
        subd_sort_offsets[w * SUBD_SORT_BUCKETS + bucket] = running;
        running = running + value;
    }
    subd_sort_bases[bucket] = running;
}

@compute @workgroup_size(64)
fn subd_sort_base_scan(@builtin(local_invocation_index) tid: u32) {
    if (tid != 0u) {
        return;
    }
    var running: u32 = 0u;
    for (var b: u32 = 0u; b < SUBD_SORT_BUCKETS; b = b + 1u) {
        let value = subd_sort_bases[b];
        subd_sort_bases[b] = running;
        running = running + value;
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
        if (subd_wg_digits[other] == digit) {
            rank = rank + 1u;
        }
    }
    let position =
        subd_sort_bases[digit] + subd_sort_offsets[wg.x * SUBD_SORT_BUCKETS + digit] + rank;
    subd_sort_out[position] = subd_sort_keys[wg.x * SUBD_SORT_THREADS + tid];
}
