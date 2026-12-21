//! Corridor guards: dilated safe-mask, segment sampling and stroke batch checks.
//!
//! Exact ports of `glyph._segment_inside_ink` / `corridor_point`:
//! a segment is inside ink when every `steps + 1` sample along it (samples
//! computed and passed by the caller to keep `math.hypot` semantics) has ink
//! within a `(2*radius+1)^2` window; the window predicate is precomputed once
//! per glyph as the safe mask.

use crate::validate;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub fn build_safe_mask(input: &[u8], width: usize, height: usize, radius: i64) -> Vec<u8> {
    let radius = radius.max(0) as i64;
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let y0 = (y as i64 - radius).max(0) as usize;
            let y1 = (y as i64 + radius).min(height as i64 - 1) as usize;
            let x0 = (x as i64 - radius).max(0) as usize;
            let x1 = (x as i64 + radius).min(width as i64 - 1) as usize;
            let mut ink = false;
            'window: for ny in y0..=y1 {
                let row = ny * width;
                for nx in x0..=x1 {
                    if input[row + nx] != 0 {
                        ink = true;
                        break 'window;
                    }
                }
            }
            if ink {
                out[y * width + x] = 1;
            }
        }
    }
    out
}

#[inline]
fn round_ties_even(value: f64) -> i64 {
    // Python's round(): half-to-even.
    value.round_ties_even() as i64
}

pub fn segment_inside(
    safe: &[u8],
    width: usize,
    height: usize,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    steps: usize,
) -> bool {
    let steps = steps.max(1) as f64;
    let dx = bx - ax;
    let dy = by - ay;
    for index in 0..=(steps as u64) {
        let index = index as f64;
        let x = round_ties_even(ax + dx * index / steps);
        let y = round_ties_even(ay + dy * index / steps);
        if x < 0 || y < 0 || x >= width as i64 || y >= height as i64 {
            return false;
        }
        if safe[y as usize * width + x as usize] == 0 {
            return false;
        }
    }
    true
}

/// All consecutive segments of a stroke stay inside the safe mask.
/// `coords` holds `2 * (count + 1)` floats (x,y pairs); `steps` has `count`
/// entries (one precomputed sample count per segment).
pub fn stroke_inside_all(
    safe: &[u8],
    width: usize,
    height: usize,
    coords: &[f64],
    steps: &[u64],
) -> bool {
    let count = steps.len();
    if coords.len() != 2 * (count + 1) {
        return false;
    }
    for i in 0..count {
        let ax = coords[2 * i];
        let ay = coords[2 * i + 1];
        let bx = coords[2 * i + 2];
        let by = coords[2 * i + 3];
        if !segment_inside(safe, width, height, ax, ay, bx, by, steps[i] as usize) {
            return false;
        }
    }
    true
}

/// # Safety
/// `input` and `output` must address non-overlapping buffers of
/// `width * height` bytes; `radius >= 0` selects the square window.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_build_safe_mask(
    input: *const u8,
    output: *mut u8,
    width: usize,
    height: usize,
    radius: i64,
) -> i32 {
    let Some(count) = validate(input, output.cast(), width, height) else {
        return 1;
    };
    if radius < 0 {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { std::slice::from_raw_parts(input, count) };
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        output.copy_from_slice(&build_safe_mask(input, width, height, radius));
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

/// # Safety
/// `safe` must address `width * height` bytes (see `pfontconv_build_safe_mask`);
/// `result` must address one `i32` receiving 1 (inside) or 0 (outside).
#[no_mangle]
pub unsafe extern "C" fn pfontconv_segment_inside(
    safe: *const u8,
    width: usize,
    height: usize,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    steps: usize,
    result: *mut i32,
) -> i32 {
    let Some(count) = validate(safe, result.cast(), width, height) else {
        return 1;
    };
    if result.is_null() {
        return 1;
    }
    let result = unsafe { &mut *result };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let safe = unsafe { std::slice::from_raw_parts(safe, count) };
        segment_inside(safe, width, height, ax, ay, bx, by, steps)
    }));
    match outcome {
        Ok(inside) => {
            *result = i32::from(inside);
            0
        }
        Err(_) => 2,
    }
}

/// # Safety
/// `safe` must address `width * height` bytes; `coords` must address
/// `2 * (segments + 1)` f64 values; `steps` must address `segments` u64
/// values; `result` must address one `i32`.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_stroke_inside_all(
    safe: *const u8,
    width: usize,
    height: usize,
    coords: *const f64,
    steps: *const u64,
    segments: usize,
    result: *mut i32,
) -> i32 {
    let Some(count) = validate(safe, result.cast(), width, height) else {
        return 1;
    };
    if result.is_null() || coords.is_null() || steps.is_null() || segments == 0 {
        return 1;
    }
    let coords_len = match segments.checked_mul(2).and_then(|n| n.checked_add(2)) {
        Some(len) => len,
        None => return 1,
    };
    let result = unsafe { &mut *result };
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let safe = unsafe { std::slice::from_raw_parts(safe, count) };
        let coords = unsafe { std::slice::from_raw_parts(coords, coords_len) };
        let steps = unsafe { std::slice::from_raw_parts(steps, segments) };
        stroke_inside_all(safe, width, height, coords, steps)
    }));
    match outcome {
        Ok(inside) => {
            *result = i32::from(inside);
            0
        }
        Err(_) => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_mask_dilates_single_pixel() {
        let input = [0u8, 0, 0, 0, 1, 0, 0, 0, 0];
        let mask = build_safe_mask(&input, 3, 3, 1);
        assert_eq!(mask, vec![1u8; 9]);
    }

    #[test]
    fn empty_region_has_no_safe_pixels() {
        let input = [0u8; 9];
        let mask = build_safe_mask(&input, 3, 3, 1);
        assert_eq!(mask, vec![0u8; 9]);
    }

    #[test]
    fn segment_inside_checks_samples() {
        // Columns 0..=2 are ink; columns 3..=5 are background, so the safe
        // mask (radius 1) covers columns 0..=3 only.
        let mut input = vec![0u8; 18];
        for y in 0..3 {
            for x in 0..3 {
                input[y * 6 + x] = 1;
            }
        }
        let mask = build_safe_mask(&input, 6, 3, 1);
        assert!(segment_inside(&mask, 6, 3, 0.0, 0.0, 3.0, 2.0, 4));
        assert!(!segment_inside(&mask, 6, 3, 0.0, 0.0, 4.0, 1.0, 4));
    }

    #[test]
    fn round_ties_even_matches_python() {
        assert_eq!(round_ties_even(2.5), 2);
        assert_eq!(round_ties_even(3.5), 4);
        assert_eq!(round_ties_even(-2.5), -2);
    }

    #[test]
    fn stroke_batch_matches_per_segment() {
        let mut input = vec![0u8; 24];
        for y in 0..4 {
            for x in 0..3 {
                input[y * 6 + x] = 1;
            }
        }
        let mask = build_safe_mask(&input, 6, 4, 1);
        let coords = [0.0, 0.0, 3.0, 3.0, 3.0, 0.0];
        let steps = [4, 3];
        assert!(stroke_inside_all(&mask, 6, 4, &coords, &steps));
        let coords = [0.0, 0.0, 3.0, 3.0, 5.0, 3.0];
        let steps = [4, 2];
        assert!(!stroke_inside_all(&mask, 6, 4, &coords, &steps));
    }
}
