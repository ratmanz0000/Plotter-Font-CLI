//! Exact ports of the float chamfer distance transform and the grassfire
//! ridge detector from `src/tools/ttf_import/engine/common/skeleton.py`.

use crate::validate;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub fn distance_to_background(input: &[u8], width: usize, height: usize) -> Vec<f64> {
    let diagonal = 2f64.sqrt();
    let big = (height + width + 2) as f64;
    let mut dist = vec![0f64; width * height];
    for (index, &value) in input.iter().enumerate() {
        if value != 0 {
            dist[index] = big;
        }
    }

    // Forward pass: top-left quadrant neighbours (already final values).
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let mut best = dist[index];
            if best == 0.0 {
                continue;
            }
            if y > 0 {
                let above = index - width;
                if x > 0 {
                    let v = dist[above - 1] + diagonal;
                    if v < best {
                        best = v;
                    }
                }
                let v = dist[above] + 1.0;
                if v < best {
                    best = v;
                }
                if x + 1 < width {
                    let v = dist[above + 1] + diagonal;
                    if v < best {
                        best = v;
                    }
                }
            }
            if x > 0 {
                let v = dist[index - 1] + 1.0;
                if v < best {
                    best = v;
                }
            }
            dist[index] = best;
        }
    }

    // Backward pass: bottom-right quadrant neighbours.
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let index = y * width + x;
            let mut best = dist[index];
            if best == 0.0 {
                continue;
            }
            if x + 1 < width {
                let v = dist[index + 1] + 1.0;
                if v < best {
                    best = v;
                }
            }
            if y + 1 < height {
                let below = index + width;
                if x > 0 {
                    let v = dist[below - 1] + diagonal;
                    if v < best {
                        best = v;
                    }
                }
                let v = dist[below] + 1.0;
                if v < best {
                    best = v;
                }
                if x + 1 < width {
                    let v = dist[below + 1] + diagonal;
                    if v < best {
                        best = v;
                    }
                }
            }
            dist[index] = best;
        }
    }
    dist
}

pub fn grassfire_ridge(
    dist: &[f64],
    source: &[u8],
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut ridge = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let d = dist[index];
            if source[index] == 0 || d <= 0.0 {
                continue;
            }
            // Keep plateaus; the second thinning pass reduces them to one
            // pixel without discarding a whole central band.
            let mut higher_neighbour = false;
            'outer: for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let ny = y as i64 + dy;
                    let nx = x as i64 + dx;
                    if ny < 0 || ny >= height as i64 || nx < 0 || nx >= width as i64 {
                        continue;
                    }
                    if dist[ny as usize * width + nx as usize] > d {
                        higher_neighbour = true;
                        break 'outer;
                    }
                }
            }
            if !higher_neighbour {
                ridge[index] = 1;
            }
        }
    }
    ridge
}

/// # Safety
/// `input` and `output` must address non-overlapping buffers of
/// `width * height` bytes; `output` is reinterpreted as `f64` values of the
/// same count (`width * height * 8` bytes valid). Non-zero input byte is ink;
/// output holds the chamfer distance to the nearest background pixel.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_chamfer_dt(
    input: *const u8,
    output: *mut f64,
    width: usize,
    height: usize,
) -> i32 {
    let Some(count) = validate(input, output.cast(), width, height) else {
        return 1;
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { std::slice::from_raw_parts(input, count) };
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        output.copy_from_slice(&distance_to_background(input, width, height));
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

/// # Safety
/// `dist` must address `width * height` f64 values produced by
/// [`pfontconv_chamfer_dt`] for the same mask; `source` and `output` must
/// address non-overlapping buffers of `width * height` bytes.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_grassfire_ridge(
    dist: *const f64,
    source: *const u8,
    output: *mut u8,
    width: usize,
    height: usize,
) -> i32 {
    let Some(count) = validate(source, output, width, height) else {
        return 1;
    };
    if dist.is_null() {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let dist = unsafe { std::slice::from_raw_parts(dist, count) };
        let source = unsafe { std::slice::from_raw_parts(source, count) };
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        output.copy_from_slice(&grassfire_ridge(dist, source, width, height));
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
    fn background_pixels_have_zero_distance() {
        let input = [0u8, 1, 1, 0];
        let dist = distance_to_background(&input, 4, 1);
        assert_eq!(dist, vec![0.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn diagonal_step_costs_sqrt2() {
        let input = [0u8, 1, 1, 1];
        let dist = distance_to_background(&input, 2, 2);
        assert_eq!(dist[0], 0.0);
        assert_eq!(dist[1], 1.0);
        assert!((dist[3] - 2f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn plateau_center_is_ridge() {
        let input = [0u8, 1, 0, 1, 1, 1, 0, 1, 0];
        let dist = distance_to_background(&input, 3, 3);
        let ridge = grassfire_ridge(&dist, &input, 3, 3);
        assert_eq!(ridge, vec![0, 0, 0, 0, 1, 0, 0, 0, 0]);
    }
}
