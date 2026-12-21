//! Skeleton topology: semantic degree map, endpoint/branch scan and junction
//! regions. Exact ports of `skeleton._deg`, the `skeleton_to_strokes` pixel
//! classification pass and `skeleton.junction_regions` (union-find over
//! branch pixels joined by short degree-2 corridors).

use crate::validate;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};

const RING: [(i64, i64); 8] = [
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
];

pub fn degree_at(skel: &[u8], width: usize, height: usize, y: usize, x: usize) -> u8 {
    let mut neighbors = [false; 8];
    let mut n8 = 0u8;
    for (slot, &(dy, dx)) in neighbors.iter_mut().zip(RING.iter()) {
        let ny = y as i64 + dy;
        let nx = x as i64 + dx;
        if ny >= 0 && ny < height as i64 && nx >= 0 && nx < width as i64 {
            let occupied = skel[ny as usize * width + nx as usize] != 0;
            *slot = occupied;
            if occupied {
                n8 += 1;
            }
        }
    }
    if n8 <= 1 {
        return 1;
    }
    // Contiguous occupied runs around the ring (index - 1 wraps to 7).
    let groups = (0..8)
        .filter(|&i| neighbors[i] && !neighbors[(i + 7) % 8])
        .count() as u8;
    if groups >= 3 {
        groups
    } else {
        2
    }
}

pub fn skeleton_topology(
    skel: &[u8],
    width: usize,
    height: usize,
) -> (Vec<u8>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut deg = vec![0u8; width * height];
    let mut pixels: Vec<u32> = Vec::new();
    let mut endpoints: Vec<u32> = Vec::new();
    let mut branches: Vec<u32> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if skel[index] == 0 {
                continue;
            }
            let d = degree_at(skel, width, height, y, x);
            deg[index] = d;
            pixels.push(y as u32);
            pixels.push(x as u32);
            if d == 1 {
                endpoints.push(y as u32);
                endpoints.push(x as u32);
            } else if d >= 3 {
                branches.push(y as u32);
                branches.push(x as u32);
            }
        }
    }
    (deg, pixels, endpoints, branches)
}

pub fn junction_regions(
    skel: &[u8],
    width: usize,
    height: usize,
    max_corridor_px: i64,
) -> Vec<Vec<(u32, u32)>> {
    if max_corridor_px <= 0 {
        return Vec::new();
    }
    let (deg, _, _, _) = skeleton_topology(skel, width, height);
    let mut branches: Vec<(usize, usize)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if skel[y * width + x] != 0 && deg[y * width + x] >= 3 {
                branches.push((y, x));
            }
        }
    }
    if branches.len() < 2 {
        return Vec::new();
    }
    let index_of: std::collections::HashMap<(usize, usize), usize> = branches
        .iter()
        .enumerate()
        .map(|(index, point)| (*point, index))
        .collect();
    let mut parent: Vec<usize> = (0..branches.len()).collect();
    let find = |parent: &mut Vec<usize>, mut node: usize| -> usize {
        while parent[node] != node {
            parent[node] = parent[parent[node]];
            node = parent[node];
        }
        node
    };
    for source in 0..branches.len() {
        let (sy, sx) = branches[source];
        let mut queue: VecDeque<(usize, usize, i64)> = VecDeque::new();
        let mut seen: std::collections::HashSet<(usize, usize)> =
            std::collections::HashSet::new();
        seen.insert((sy, sx));
        queue.push_back((sy, sx, 0));
        while let Some((y, x, distance)) = queue.pop_front() {
            if distance >= max_corridor_px {
                continue;
            }
            for &(dy, dx) in RING.iter() {
                if dy == 0 && dx == 0 {
                    continue;
                }
                let ny = y as i64 + dy;
                let nx = x as i64 + dx;
                if ny < 0 || ny >= height as i64 || nx < 0 || nx >= width as i64 {
                    continue;
                }
                let neighbor = (ny as usize, nx as usize);
                if skel[ny as usize * width + nx as usize] == 0 || seen.contains(&neighbor) {
                    continue;
                }
                if let Some(&neighbor_index) = index_of.get(&neighbor) {
                    let left_root = find(&mut parent, source);
                    let right_root = find(&mut parent, neighbor_index);
                    if left_root != right_root {
                        parent[right_root] = left_root;
                    }
                    continue;
                }
                if deg[ny as usize * width + nx as usize] != 2 {
                    continue;
                }
                seen.insert(neighbor);
                queue.push_back((neighbor.0, neighbor.1, distance + 1));
            }
        }
    }
    // Group by root; insertion order follows the branch scan order.
    let mut order: Vec<usize> = Vec::new();
    let mut groups: std::collections::HashMap<usize, Vec<(u32, u32)>> =
        std::collections::HashMap::new();
    for index in 0..branches.len() {
        let root = find(&mut parent, index);
        let group = groups.entry(root).or_insert_with(|| {
            order.push(root);
            Vec::new()
        });
        group.push((branches[index].0 as u32, branches[index].1 as u32));
    }
    order
        .into_iter()
        .filter_map(|root| {
            let group = groups.remove(&root)?;
            if group.len() >= 2 {
                Some(group)
            } else {
                None
            }
        })
        .collect()
}

/// # Safety
/// `skel` and `deg` must address `width * height` bytes; `pixels`,
/// `endpoints` and `branches` must address `2 * width * height` u32 values
/// each; the three `out_*` pointers must address one i64 each.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_skeleton_topology(
    skel: *const u8,
    width: usize,
    height: usize,
    deg: *mut u8,
    pixels: *mut u32,
    endpoints: *mut u32,
    branches: *mut u32,
    out_pixels_n: *mut i64,
    out_endpoints_n: *mut i64,
    out_branches_n: *mut i64,
) -> i32 {
    let Some(count) = validate(skel, deg, width, height) else {
        return 1;
    };
    if pixels.is_null()
        || endpoints.is_null()
        || branches.is_null()
        || out_pixels_n.is_null()
        || out_endpoints_n.is_null()
        || out_branches_n.is_null()
    {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let skel = unsafe { std::slice::from_raw_parts(skel, count) };
        let deg_out = unsafe { std::slice::from_raw_parts_mut(deg, count) };
        let cap = 2 * count;
        let pixels_out = unsafe { std::slice::from_raw_parts_mut(pixels, cap) };
        let endpoints_out = unsafe { std::slice::from_raw_parts_mut(endpoints, cap) };
        let branches_out = unsafe { std::slice::from_raw_parts_mut(branches, cap) };
        let (deg_map, pixel_list, endpoint_list, branch_list) =
            skeleton_topology(skel, width, height);
        deg_out.copy_from_slice(&deg_map);
        pixels_out[..pixel_list.len()].copy_from_slice(&pixel_list);
        endpoints_out[..endpoint_list.len()].copy_from_slice(&endpoint_list);
        branches_out[..branch_list.len()].copy_from_slice(&branch_list);
        unsafe {
            *out_pixels_n = pixel_list.len() as i64;
            *out_endpoints_n = endpoint_list.len() as i64;
            *out_branches_n = branch_list.len() as i64;
        }
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

/// # Safety
/// `skel` must address `width * height` bytes; `out_pairs` must address
/// `2 * width * height` u32 values; `out_offsets` must address
/// `width * height + 1` i64 values; `out_groups`/`out_total` one i32/i64.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_junction_regions(
    skel: *const u8,
    width: usize,
    height: usize,
    max_corridor_px: i64,
    out_pairs: *mut u32,
    out_offsets: *mut i64,
    out_groups: *mut i32,
    out_total: *mut i64,
) -> i32 {
    let Some(count) = validate(skel, out_pairs.cast(), width, height) else {
        return 1;
    };
    if out_offsets.is_null() || out_groups.is_null() || out_total.is_null() {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let skel = unsafe { std::slice::from_raw_parts(skel, count) };
        let pairs_out = unsafe { std::slice::from_raw_parts_mut(out_pairs, 2 * count) };
        let offsets_out = unsafe { std::slice::from_raw_parts_mut(out_offsets, count + 1) };
        let regions = junction_regions(skel, width, height, max_corridor_px);
        let mut offsets = Vec::with_capacity(regions.len() + 1);
        offsets.push(0i64);
        let mut flat: Vec<u32> = Vec::new();
        for region in &regions {
            for &(y, x) in region {
                flat.push(y);
                flat.push(x);
            }
            offsets.push((flat.len() / 2) as i64);
        }
        pairs_out[..flat.len()].copy_from_slice(&flat);
        for rest in offsets_out[offsets.len()..].iter_mut() {
            *rest = offsets[offsets.len() - 1];
        }
        offsets_out[..offsets.len()].copy_from_slice(&offsets);
        unsafe {
            *out_groups = regions.len() as i32;
            *out_total = (flat.len() / 2) as i64;
        }
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_line_has_degree_two() {
        let skel = [0u8, 1, 0, 0, 1, 0, 0, 1, 0];
        let (deg, _, _, _) = skeleton_topology(&skel, 3, 3);
        assert_eq!(deg[1], 1);
        assert_eq!(deg[4], 2);
        assert_eq!(deg[7], 1);
    }

    #[test]
    fn t_junction_has_degree_three() {
        // Two pixels per arm keep each tip outside the other arms' 8-neighborhood.
        let skel = [
            0u8, 0, 1, 0, 0,
            0, 0, 1, 0, 0,
            1, 1, 1, 1, 1,
        ];
        let (deg, _, endpoints, branches) = skeleton_topology(&skel, 5, 3);
        assert_eq!(deg[12], 3);
        assert_eq!(endpoints, [0, 2, 2, 0, 2, 4]);
        assert_eq!(branches, [2, 2]);
    }

    #[test]
    fn diagonal_stair_is_pass_through() {
        let skel = [
            1u8, 0, 0,
            1, 1, 0,
            0, 1, 1,
        ];
        let (deg, _, _, _) = skeleton_topology(&skel, 3, 3);
        assert_eq!(deg[4], 2);
    }

    #[test]
    fn junction_regions_merge_nearby_branches() {
        // Two T-junctions joined by a 2-pixel corridor.
        let skel = [
            0u8, 1, 0, 0, 0, 0, 0, 1, 0,
            0, 1, 0, 0, 0, 0, 0, 1, 0,
            1, 1, 1, 1, 1, 1, 1, 1, 1,
        ];
        let regions = junction_regions(&skel, 9, 3, 6);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].len(), 2);
    }

    #[test]
    fn isolated_branch_has_no_region() {
        let skel = [
            0u8, 1, 0,
            0, 1, 0,
            1, 1, 1,
        ];
        let regions = junction_regions(&skel, 3, 3, 6);
        assert!(regions.is_empty());
    }
}
