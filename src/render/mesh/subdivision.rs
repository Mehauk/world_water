use std::collections::HashMap;

pub const SUBD_MAX_LEVEL: u32 = 20;
pub const SUBD_ROOT_KEY: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubdOp {
    Merge,
    Subdivide,
    Keep,
}

pub fn subd_op_code(op: SubdOp) -> u32 {
    match op {
        SubdOp::Merge => 0,
        SubdOp::Subdivide => 1,
        SubdOp::Keep => 2,
    }
}

pub fn subd_level(key: u32) -> u32 {
    (u32::BITS - key.leading_zeros()) - 1
}

pub fn subd_parent(key: u32) -> u32 {
    key >> 1
}

pub fn subd_children(key: u32) -> (u32, u32) {
    (key << 1, key << 1 | 1)
}

pub fn subd_sibling(key: u32) -> u32 {
    key ^ 1
}

pub fn subd_area_mass(keys: &[u32]) -> f64 {
    keys.iter()
        .map(|key| 0.5f64.powi(subd_level(*key) as i32))
        .sum()
}

pub fn subd_sort(keys: &mut [u32]) {
    keys.sort_unstable();
}

pub fn subd_apply(keys: &[u32], ops: &[SubdOp]) -> Vec<u32> {
    assert_eq!(keys.len(), ops.len());
    let op_of: HashMap<u32, SubdOp> = keys.iter().copied().zip(ops.iter().copied()).collect();
    let present = |key: u32| op_of.contains_key(&key);
    let op_of = |key: u32| -> Option<SubdOp> { op_of.get(&key).copied() };
    let mut output = Vec::with_capacity(keys.len() * 2);
    for (index, key) in keys.iter().enumerate() {
        let mut op = ops[index];
        if op == SubdOp::Merge && subd_level(*key) > 0 {
            let sibling = subd_sibling(*key);
            let both_merge = present(sibling) && op_of(sibling) == Some(SubdOp::Merge);
            if !both_merge {
                op = SubdOp::Keep;
            }
        }
        match op {
            SubdOp::Merge => {
                if key & 1 == 0 {
                    output.push(subd_parent(*key));
                }
            }
            SubdOp::Subdivide => {
                if subd_level(*key) < SUBD_MAX_LEVEL {
                    let (child_a, child_b) = subd_children(*key);
                    output.push(child_a);
                    output.push(child_b);
                } else {
                    output.push(*key);
                }
            }
            SubdOp::Keep => output.push(*key),
        }
    }
    subd_sort(&mut output);
    output.dedup();
    output
}

pub fn subd_prefix_sort(keys: &[u32]) -> Vec<u32> {
    if keys.is_empty() {
        return Vec::new();
    }
    let bits = 32 - keys.iter().map(|k| k.leading_zeros()).min().unwrap();
    let mut data = keys.to_vec();
    let mut scratch = vec![0u32; data.len()];
    for pass in 0..((bits + 10) / 11) {
        let shift = pass * 11;
        let mut counts = [0usize; 2048];
        for key in &data {
            counts[((key >> shift) & 0x7FF) as usize] += 1;
        }
        let mut offsets = [0usize; 2048];
        let mut running = 0usize;
        for bucket in 0..2048 {
            offsets[bucket] = running;
            running += counts[bucket];
        }
        for key in &data {
            let bucket = ((key >> shift) & 0x7FF) as usize;
            scratch[offsets[bucket]] = *key;
            offsets[bucket] += 1;
        }
        std::mem::swap(&mut data, &mut scratch);
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops_all(len: usize, op: SubdOp) -> Vec<SubdOp> {
        vec![op; len]
    }

    #[test]
    fn key_algebra_matches_the_slide_rules() {
        assert_eq!(subd_level(SUBD_ROOT_KEY), 0);
        assert_eq!(subd_level(0b0101), 2);
        assert_eq!(subd_parent(0b0101), 0b010);
        assert_eq!(subd_children(0b00), (0b000, 0b001));
        assert_eq!(subd_sibling(0b1010), 0b1011);
    }

    #[test]
    fn subdivide_doubles_and_merge_halves() {
        let keys = vec![SUBD_ROOT_KEY];
        let subdivided = subd_apply(&keys, &ops_all(1, SubdOp::Subdivide));
        assert_eq!(subdivided, vec![0b10, 0b11]);
        let merged = subd_apply(&subdivided, &ops_all(2, SubdOp::Merge));
        assert_eq!(merged, vec![SUBD_ROOT_KEY]);
    }

    #[test]
    fn area_mass_is_conserved_across_every_op_mix() {
        let keys = vec![SUBD_ROOT_KEY];
        let mut current = keys;
        let mut state: u64 = 12345;
        for step in 0..200 {
            let before = subd_area_mass(&current);
            let may_grow = current.len() < 512;
            let ops: Vec<SubdOp> = current
                .iter()
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(11);
                    match (state >> 33) % 3 {
                        0 => SubdOp::Merge,
                        1 if may_grow => SubdOp::Subdivide,
                        1 => SubdOp::Merge,
                        _ => SubdOp::Keep,
                    }
                })
                .collect();
            current = subd_apply(&current, &ops);
            let after = subd_area_mass(&current);
            assert!(
                (before - after).abs() < 1.0e-9,
                "step {step}: area mass drifted {before} -> {after}"
            );
        }
    }

    #[test]
    fn merge_without_sibling_downgrades_to_keep() {
        let keys = vec![0b101];
        let output = subd_apply(&keys, &[SubdOp::Merge]);
        assert_eq!(output, vec![0b101]);
    }

    #[test]
    fn merge_with_non_merging_sibling_downgrades_to_keep() {
        let keys = vec![0b100, 0b101];
        let output = subd_apply(&keys, &[SubdOp::Merge, SubdOp::Keep]);
        assert_eq!(output, vec![0b100, 0b101]);
    }

    #[test]
    fn sorted_siblings_are_adjacent() {
        let mut keys = vec![0b1101, 0b1000, 0b1001, 0b11];
        subd_sort(&mut keys);
        assert_eq!(keys, vec![0b11, 0b1000, 0b1001, 0b1101]);
        assert_eq!(keys[1] ^ 1, keys[2]);
    }

    #[test]
    fn the_gpu_sort_shares_the_radix_geometry() {
        let source = include_str!("../../shaders/water/subd_sort.wesl");
        assert!(source.contains("const SUBD_SORT_BUCKETS: u32 = 2048u;"));
        assert!(source.contains("const SUBD_SORT_DIGIT_BITS: u32 = 11u;"));
        assert!(source.contains("const SUBD_SORT_THREADS: u32 = 64u;"));
        assert!(!source.contains("if (tid != 0u)"));
        assert!(source.contains("fn subd_scan_block_sums"));
        assert!(source.contains("subd_wg_scan_blocks[tid] = subd_wg_scan_blocks[tid] + add;"));
        assert!(source.contains("return subd_wg_scan_blocks[tid] - own;"));
        assert!(source.contains("subd_sort_bases[bucket] = subd_wg_scan_blocks[SUBD_SORT_THREADS - 1u];"));
    }

    fn blocked_exclusive_scan(values: &[u32], per_thread: usize) -> Vec<u32> {
        let threads = values.len() / per_thread;
        let mut within = vec![0u32; values.len()];
        let mut own = vec![0u32; threads];
        for t in 0..threads {
            let mut running = 0u32;
            for k in 0..per_thread {
                let i = t * per_thread + k;
                within[i] = running;
                running += values[i];
            }
            own[t] = running;
        }
        let mut inclusive = own.clone();
        let mut stride = 1usize;
        while stride < threads {
            let snapshot = inclusive.clone();
            for t in 0..threads {
                if t >= stride {
                    inclusive[t] += snapshot[t - stride];
                }
            }
            stride *= 2;
        }
        let mut out = vec![0u32; values.len()];
        for t in 0..threads {
            let prefix = inclusive[t] - own[t];
            for k in 0..per_thread {
                let i = t * per_thread + k;
                out[i] = prefix + within[i];
            }
        }
        out
    }

    #[test]
    fn the_blocked_scan_matches_a_serial_exclusive_scan() {
        let mut state: u64 = 7;
        for (len, per_thread) in [(512usize, 8usize), (2048usize, 32usize)] {
            let values: Vec<u32> = (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) % 977) as u32 + 1
                })
                .collect();
            let mut running = 0u32;
            let expected: Vec<u32> = values
                .iter()
                .map(|v| {
                    let at = running;
                    running += v;
                    at
                })
                .collect();
            assert_eq!(blocked_exclusive_scan(&values, per_thread), expected);
        }
    }

    #[test]
    fn the_shader_mirrors_the_key_algebra_constants() {
        assert_eq!(subd_op_code(SubdOp::Merge), 0);
        assert_eq!(subd_op_code(SubdOp::Subdivide), 1);
        assert_eq!(subd_op_code(SubdOp::Keep), 2);
        let source = include_str!("../../shaders/water/subd_ocean.wesl");
        assert!(source.contains(&format!("const SUBD_MAX_LEVEL: u32 = {SUBD_MAX_LEVEL}u;")));
        assert!(source.contains(&format!("const SUBD_ROOT_KEY: u32 = {SUBD_ROOT_KEY}u;")));
        assert!(source.contains("const SUBD_OP_MERGE: u32 = 0u;"));
        assert!(source.contains("const SUBD_OP_SUBDIVIDE: u32 = 1u;"));
        assert!(source.contains("const SUBD_OP_KEEP: u32 = 2u;"));
    }

    #[test]
    fn prefix_sort_matches_std_sort_on_random_keys() {
        let mut state: u64 = 99;
        let keys: Vec<u32> = (0..5000)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 33) % (1 << 21)) as u32 | 1
            })
            .collect();
        let expected = {
            let mut copy = keys.clone();
            copy.sort_unstable();
            copy
        };
        assert_eq!(subd_prefix_sort(&keys), expected);
    }
}
