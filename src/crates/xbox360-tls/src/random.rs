//! Random bytes for `getrandom`, which has no backend for this system, from
//! the kernel's generator.

use xbox360_sys::xboxkrnl;

/// # Safety
///
/// `dest` is writable for `len` bytes, as `getrandom` promises.
#[unsafe(no_mangle)]
unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), getrandom::Error> {
    let mut left = len;
    let mut at = dest;
    while left > 0 {
        let part = left.min(u32::MAX as usize);
        // SAFETY: `at` is writable for `part` bytes, the rest of `dest`.
        unsafe { xboxkrnl::XeCryptRandom(at, part as u32) };
        left -= part;
        at = at.wrapping_add(part);
    }
    Ok(())
}
