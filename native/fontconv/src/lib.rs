//! Unified native backend for the P-Plotter font-conversion pipeline.
//!
//! Single cdylib exposing a small C ABI (`pfontconv_*`) over the hot pixel
//! stages of `src/tools/ttf_import/engine/common/skeleton.py`:
//!
//! - `pfontconv_zs_thin` — Zhang–Suen thinning via `centerline-trace` (ready crate).
//! - `pfontconv_zs_thin_protected` — exact port of the Python active-set
//!   Zhang–Suen with protected pixels (no crate supports protected thinning).
//! - `pfontconv_chamfer_dt` — exact port of the float sqrt(2) two-pass chamfer
//!   distance transform (`imageproc` uses integer Borgefors weights, so a crate
//!   cannot reproduce Python output bit-for-bit).
//! - `pfontconv_grassfire_ridge` — exact port of the grassfire ridge detector.
//! - `pfontconv_fill_holes` — exact port of the 7/8-neighbour pinhole filler.
//!
//! All functions take row-major buffers (`width * height`, non-zero = ink)
//! and return a status code: 0 = ok, 1 = invalid arguments, 2 = panic.

mod components;
mod corridor;
mod dist;
mod morph;
mod trace;
mod zs;

/// ABI version of this library; the Python adapter validates it on load.
#[no_mangle]
pub extern "C" fn pfontconv_abi_version() -> u32 {
    1
}

pub(crate) const MAX_PIXELS: usize = 16_000_000;

pub(crate) fn validate(
    input: *const u8,
    output: *const u8,
    width: usize,
    height: usize,
) -> Option<usize> {
    let count = width.checked_mul(height)?;
    if input.is_null() || output.is_null() || count == 0 || count > MAX_PIXELS {
        return None;
    }
    Some(count)
}

#[cfg(test)]
mod tests {
    #[test]
    fn abi_version_is_stable() {
        assert_eq!(super::pfontconv_abi_version(), 1);
    }
}
