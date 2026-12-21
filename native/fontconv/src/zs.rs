//! Zhang–Suen thinning: `centerline-trace` for plain masks, an exact port of
//! the Python active-set implementation for masks with protected pixels.

use crate::{validate, MAX_PIXELS};
use centerline_trace::filters::BiLevelImage;
use centerline_trace::image::GrayImage;
use centerline_trace::skeleton::{thin_with, ThinningAlgorithm};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub fn thin_centerline(input: &[u8], width: usize, height: usize) -> Vec<u8> {
    let padded_width = width + 2;
    let padded_height = height + 2;
    let mut gray = GrayImage::filled(padded_width, padded_height, 255);
    for y in 0..height {
        for x in 0..width {
            if input[y * width + x] != 0 {
                gray.set(x + 1, y + 1, 0);
            }
        }
    }
    let bitmap = BiLevelImage::threshold(&gray, 128);
    let skeleton = thin_with(&bitmap, ThinningAlgorithm::ZhangSuen);
    let mut output = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            output[y * width + x] = u8::from(skeleton.get(x + 1, y + 1));
        }
    }
    output
}

#[derive(Clone, Copy)]
struct Px(usize, usize);

#[inline]
fn neighbors(img: &[u8], stride: usize, y: usize, x: usize) -> [u8; 8] {
    let row = y * stride;
    [
        img[row - stride + x],
        img[row - stride + x + 1],
        img[row + x + 1],
        img[row + stride + x + 1],
        img[row + stride + x],
        img[row + stride + x - 1],
        img[row + x - 1],
        img[row - stride + x - 1],
    ]
}

#[inline]
fn transitions(n: &[u8; 8]) -> u32 {
    (0..8)
        .filter(|&i| n[i] == 0 && n[(i + 1) % 8] == 1)
        .count() as u32
}

/// Exact port of `skeletonize_binary` from
/// `src/tools/ttf_import/engine/common/skeleton.py` (active-set Zhang–Suen).
///
/// `prot` is a `width * height` mask in source coordinates; a non-zero byte
/// protects the pixel from deletion. The result must be identical to the
/// Python output for every input (verified by the integration tests).
pub fn thin_protected(
    source: &[u8],
    prot: Option<&[u8]>,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let stride = width + 2;
    let mut img = vec![0u8; stride * (height + 2)];
    for y in 0..height {
        for x in 0..width {
            if source[y * width + x] != 0 {
                img[(y + 1) * stride + (x + 1)] = 1;
            }
        }
    }
    let is_protected = |y: usize, x: usize| -> bool {
        match prot {
            Some(prot) => prot[(y - 1) * width + (x - 1)] != 0,
            None => false,
        }
    };

    // Initial candidate set: all ink border pixels.
    let mut candidates: Vec<Px> = Vec::new();
    for y in 1..=height {
        for x in 1..=width {
            if img[y * stride + x] == 0 || is_protected(y, x) {
                continue;
            }
            let n = neighbors(&img, stride, y, x);
            if n.iter().any(|&value| value == 0) {
                candidates.push(Px(y, x));
            }
        }
    }

    while !candidates.is_empty() {
        let mut to_remove_1: Vec<Px> = Vec::new();
        for &Px(y, x) in &candidates {
            if img[y * stride + x] == 0 {
                continue;
            }
            let n = neighbors(&img, stride, y, x);
            let b: u32 = n.iter().map(|&v| u32::from(v)).sum();
            if (2..=6).contains(&b) && transitions(&n) == 1 {
                if !(n[0] != 0 && n[2] != 0 && n[4] != 0) && !(n[2] != 0 && n[4] != 0 && n[6] != 0)
                {
                    to_remove_1.push(Px(y, x));
                }
            }
        }
        for &Px(y, x) in &to_remove_1 {
            img[y * stride + x] = 0;
        }

        // Pass 2 must also test pixels that only became border due to pass-1
        // removals in this same iteration (the original full scan did too).
        let mut to_remove_2: Vec<Px> = Vec::new();
        let mut seen_extra: Vec<Px> = Vec::new();
        let mut p2set: std::collections::HashSet<(usize, usize)> =
            candidates.iter().map(|&Px(y, x)| (y, x)).collect();
        for &Px(y, x) in &to_remove_1 {
            for ny in (y - 1)..=(y + 1) {
                for nx in (x - 1)..=(x + 1) {
                    let p = (ny, nx);
                    if p != (y, x) && img[ny * stride + nx] != 0 && !p2set.contains(&p)
                        && !is_protected(ny, nx)
                    {
                        p2set.insert(p);
                        seen_extra.push(Px(ny, nx));
                    }
                }
            }
        }
        for &Px(y, x) in &candidates {
            if img[y * stride + x] == 0 {
                continue;
            }
            let n = neighbors(&img, stride, y, x);
            let b: u32 = n.iter().map(|&v| u32::from(v)).sum();
            if (2..=6).contains(&b) && transitions(&n) == 1 {
                if !(n[0] != 0 && n[2] != 0 && n[6] != 0) && !(n[0] != 0 && n[4] != 0 && n[6] != 0)
                {
                    to_remove_2.push(Px(y, x));
                }
            }
        }
        for &Px(y, x) in &seen_extra {
            if img[y * stride + x] == 0 {
                continue;
            }
            let n = neighbors(&img, stride, y, x);
            let b: u32 = n.iter().map(|&v| u32::from(v)).sum();
            if (2..=6).contains(&b) && transitions(&n) == 1 {
                if !(n[0] != 0 && n[2] != 0 && n[6] != 0) && !(n[0] != 0 && n[4] != 0 && n[6] != 0)
                {
                    to_remove_2.push(Px(y, x));
                }
            }
        }
        for &Px(y, x) in &to_remove_2 {
            img[y * stride + x] = 0;
        }

        if to_remove_1.is_empty() && to_remove_2.is_empty() {
            break;
        }

        // Next candidates = on-neighbours of just-removed pixels (only they
        // can have become border / newly removable).
        let mut next_candidates: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        for removed in to_remove_1.iter().chain(to_remove_2.iter()) {
            let Px(y, x) = *removed;
            for ny in (y - 1)..=(y + 1) {
                for nx in (x - 1)..=(x + 1) {
                    if (ny != y || nx != x) && img[ny * stride + nx] != 0 && !is_protected(ny, nx)
                    {
                        next_candidates.insert((ny, nx));
                    }
                }
            }
        }
        candidates = next_candidates
            .into_iter()
            .map(|(y, x)| Px(y, x))
            .collect();
    }

    let mut output = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            output[y * width + x] = img[(y + 1) * stride + (x + 1)];
        }
    }
    output
}

/// # Safety
/// Both pointers must address non-overlapping buffers of `width * height`
/// bytes. They must stay valid for the duration of the call. A non-zero input
/// byte is ink.
#[no_mangle]
pub unsafe extern "C" fn pfontconv_zs_thin(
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
        output.copy_from_slice(&thin_centerline(input, width, height));
    }));
    if result.is_ok() {
        0
    } else {
        2
    }
}

/// # Safety
/// Same contract as [`pfontconv_zs_thin`]; `prot` must additionally address a
/// buffer of `width * height` bytes (pass null for no protected pixels).
#[no_mangle]
pub unsafe extern "C" fn pfontconv_zs_thin_protected(
    input: *const u8,
    prot: *const u8,
    output: *mut u8,
    width: usize,
    height: usize,
) -> i32 {
    let Some(count) = validate(input, output, width, height) else {
        return 1;
    };
    if !prot.is_null() && count > MAX_PIXELS {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let input = unsafe { std::slice::from_raw_parts(input, count) };
        let prot = if prot.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(prot, count) })
        };
        let output = unsafe { std::slice::from_raw_parts_mut(output, count) };
        output.copy_from_slice(&thin_protected(input, prot, width, height));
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
    fn keeps_single_ink_pixel() {
        let input = [0, 0, 0, 0, 1, 0, 0, 0, 0];
        let output = thin_centerline(&input, 3, 3);
        assert_eq!(input, output.as_slice());
    }

    #[test]
    fn protected_pixel_survives_full_block() {
        let input = [1u8; 9];
        let mut prot = [0u8; 9];
        prot[4] = 1;
        let output = thin_protected(&input, Some(&prot), 3, 3);
        assert_eq!(output, vec![0, 0, 0, 0, 1, 0, 0, 0, 0]);
        let bare = thin_protected(&input, None, 3, 3);
        assert_eq!(bare, output);
    }

    #[test]
    fn full_block_thins_to_one_pixel() {
        let input = [1u8; 25];
        let output = thin_protected(&input, None, 5, 5);
        assert_eq!(output.iter().sum::<u8>(), 1);
    }
}
