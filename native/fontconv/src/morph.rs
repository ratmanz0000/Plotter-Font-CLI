//! Exact port of the 7/8-neighbour pinhole filler
//! (`_fill_holes` in `src/tools/ttf_import/engine/common/skeleton.py`).

use crate::validate;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub fn fill_holes(input: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = input.to_vec();
    if height < 3 || width < 3 {
        return out;
    }
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            if out[y * width + x] != 0 {
                continue;
            }
            let mut ink = 0u32;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    if input[((y as i64 + dy) * width as i64 + (x as i64 + dx)) as usize] != 0 {
                        ink += 1;
                    }
                }
            }
            if ink >= 7 {
                out[y * width + x] = 1;
            }
        }
    }
    out
}

/// # Safety
/// `input` and `output` must address non-overlapping buffers of
/// `width * height` bytes. A non-zero input byte is ink; background pixels
/// whose 8-neighbourhood holds at least 7 ink pixels are filled.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_fill_holes(
    input: *const u8,
    output: *mut u8,
    width: usize,
    height: usize,
) -> i32 {
    let Some(count) = validate(input, output, width, height) else {
        return 1;
    };
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { std::slice::from_raw_parts(input, count) };
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        output.copy_from_slice(&fill_holes(input, width, height));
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
    fn fills_single_pinhole() {
        let input = [
            1, 1, 1,
            1, 0, 1,
            1, 1, 1,
        ];
        let output = fill_holes(&input, 3, 3);
        assert_eq!(output, vec![1u8; 9]);
    }

    #[test]
    fn enclosed_hole_is_not_filled() {
        let mut input = [1u8; 49];
        for y in 2..5 {
            for x in 2..5 {
                input[y * 7 + x] = 0;
            }
        }
        let output = fill_holes(&input, 7, 7);
        assert_eq!(output, input);
    }
}
