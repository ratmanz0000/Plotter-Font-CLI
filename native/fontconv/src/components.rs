//! Connected-component labeling and hole detection.
//!
//! Exact ports of `skeleton._components` (8-connected DFS, discovery order =
//! row-major first-pixel scan, pixels in stack-pop order) and
//! `skeleton._component_has_hole` (4-connected outside flood over the bbox).

use crate::validate;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub struct ComponentPixels {
    /// Label map: 0 = background, 1..n = component id in discovery order.
    pub labels: Vec<i32>,
    /// Pixels per component in DFS pop order, flattened as (y, x) pairs.
    pub pixels: Vec<u32>,
    /// `n + 1` offsets into `pixels` (pairs), component `i` occupies
    /// `pixels[offsets[i] * 2 .. offsets[i + 1] * 2]`.
    pub offsets: Vec<i64>,
}

pub fn components(input: &[u8], width: usize, height: usize) -> ComponentPixels {
    let mut labels = vec![0i32; width * height];
    let mut pixels: Vec<u32> = Vec::new();
    let mut offsets: Vec<i64> = vec![0i64];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut label = 0i32;
    for sy in 0..height {
        for sx in 0..width {
            let index = sy * width + sx;
            if input[index] == 0 || labels[index] != 0 {
                continue;
            }
            label += 1;
            labels[index] = label;
            stack.clear();
            stack.push((sy, sx));
            while let Some((cy, cx)) = stack.pop() {
                pixels.push(cy as u32);
                pixels.push(cx as u32);
                for dy in -1i64..=1 {
                    for dx in -1i64..=1 {
                        let ny = cy as i64 + dy;
                        let nx = cx as i64 + dx;
                        if ny < 0 || ny >= height as i64 || nx < 0 || nx >= width as i64 {
                            continue;
                        }
                        let neighbor = ny as usize * width + nx as usize;
                        if input[neighbor] != 0 && labels[neighbor] == 0 {
                            labels[neighbor] = label;
                            stack.push((ny as usize, nx as usize));
                        }
                    }
                }
            }
            offsets.push((pixels.len() / 2) as i64);
        }
    }
    ComponentPixels {
        labels,
        pixels,
        offsets,
    }
}

pub fn component_has_hole(pixels: &[(u32, u32)]) -> bool {
    if pixels.is_empty() {
        return false;
    }
    let mut ymin = i64::MAX;
    let mut ymax = i64::MIN;
    let mut xmin = i64::MAX;
    let mut xmax = i64::MIN;
    for &(y, x) in pixels {
        ymin = ymin.min(y as i64);
        ymax = ymax.max(y as i64);
        xmin = xmin.min(x as i64);
        xmax = xmax.max(x as i64);
    }
    let bh = (ymax - ymin + 1) as usize;
    let bw = (xmax - xmin + 1) as usize;
    let mut ink = vec![false; bh * bw];
    for &(y, x) in pixels {
        ink[(y as i64 - ymin) as usize * bw + (x as i64 - xmin) as usize] = true;
    }
    let mut outside = vec![false; bh * bw];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    for by in 0..bh {
        for bx in 0..bw {
            let on_border = by == 0 || by == bh - 1 || bx == 0 || bx == bw - 1;
            if on_border && !ink[by * bw + bx] {
                stack.push((by, bx));
            }
        }
    }
    while let Some((cy, cx)) = stack.pop() {
        if outside[cy * bw + cx] {
            continue;
        }
        outside[cy * bw + cx] = true;
        for (ny, nx) in [
            (cy as i64 - 1, cx as i64),
            (cy as i64 + 1, cx as i64),
            (cy as i64, cx as i64 - 1),
            (cy as i64, cx as i64 + 1),
        ] {
            if ny < 0 || ny >= bh as i64 || nx < 0 || nx >= bw as i64 {
                continue;
            }
            let index = ny as usize * bw + nx as usize;
            if !ink[index] && !outside[index] {
                stack.push((ny as usize, nx as usize));
            }
        }
    }
    (0..bh * bw).any(|index| !ink[index] && !outside[index])
}

/// # Safety
/// `input`, `labels` (`width * height` i32), `offsets` (`width * height + 1`
/// i64) and `pixels` (`2 * width * height` u32) must address valid buffers;
/// `out_count`/`out_total` must address one i32/i64 each. Component count and
/// pixel totals never exceed the buffer capacities.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_components(
    input: *const u8,
    labels: *mut i32,
    offsets: *mut i64,
    pixels: *mut u32,
    width: usize,
    height: usize,
    out_count: *mut i32,
    out_total: *mut i64,
) -> i32 {
    let Some(count) = validate(input, labels.cast(), width, height) else {
        return 1;
    };
    if offsets.is_null() || pixels.is_null() || out_count.is_null() || out_total.is_null() {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { std::slice::from_raw_parts(input, count) };
        let labels_out = unsafe { std::slice::from_raw_parts_mut(labels, count) };
        let offsets_out = unsafe { std::slice::from_raw_parts_mut(offsets, count + 1) };
        let pixels_out = unsafe { std::slice::from_raw_parts_mut(pixels, 2 * count) };
        let components = components(input, width, height);
        labels_out.copy_from_slice(&components.labels);
        offsets_out[..components.offsets.len()].copy_from_slice(&components.offsets);
        for rest in offsets_out[components.offsets.len()..].iter_mut() {
            *rest = components.offsets[components.offsets.len() - 1];
        }
        pixels_out[..components.pixels.len()].copy_from_slice(&components.pixels);
        unsafe {
            *out_count = components.offsets.len() as i32 - 1;
            *out_total = components.pixels.len() as i64;
        }
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

/// # Safety
/// `pixels` must address `2 * count` u32 values as (y, x) pairs of one
/// component; `result` must address one i32 receiving 1/0.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_component_has_hole(
    pixels: *const u32,
    count: usize,
    result: *mut i32,
) -> i32 {
    if result.is_null() || (count > 0 && pixels.is_null()) {
        return 1;
    }
    let buffer = unsafe { std::slice::from_raw_parts(pixels, 2 * count) };
    let pairs: Vec<(u32, u32)> = buffer.chunks_exact(2).map(|c| (c[0], c[1])).collect();
    let outcome = catch_unwind(AssertUnwindSafe(|| component_has_hole(&pairs)));
    match outcome {
        Ok(has_hole) => {
            unsafe { *result = i32::from(has_hole) };
            0
        }
        Err(_) => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_components_in_discovery_order() {
        let input = [
            1, 0, 1,
            0, 0, 0,
            1, 0, 1,
        ];
        let result = components(&input, 3, 3);
        assert_eq!(result.offsets, vec![0, 1, 2, 3, 4]);
        assert_eq!(result.labels, vec![1, 0, 2, 0, 0, 0, 3, 0, 4]);
    }

    #[test]
    fn eight_connected_blob_is_one_component() {
        let input = [
            1, 1, 0,
            1, 1, 0,
            0, 0, 0,
        ];
        let result = components(&input, 3, 3);
        assert_eq!(result.offsets.len() - 1, 1);
        assert_eq!(result.pixels.len(), 8);
    }

    #[test]
    fn ring_has_hole_blob_does_not() {
        let ring = [
            (0u32, 0u32), (0, 1), (0, 2),
            (1, 0), (1, 2),
            (2, 0), (2, 1), (2, 2),
        ];
        assert!(component_has_hole(&ring));
        let blob = [(0u32, 0u32), (0, 1), (1, 0), (1, 1)];
        assert!(!component_has_hole(&blob));
    }
}
