//! Global allocator for the Xbox 360 devkit.
//!
//! Backed by the kernel pool (`ExAllocatePoolWithTag`/`ExFreePool`). The pool
//! guarantees at least machine-word alignment, so an over-allocation shim
//! stores the pool address just below the aligned pointer it returns.
//!
//! The pool has a limit of its own: on a retail console it had no 512 KB left
//! at 123 MB in use, with 259 MB of memory free. So large blocks of a title are
//! virtual memory of their own, in pages of 64 KB, which is where a title's heap
//! usually is.

use crate::alloc::Layout;
use crate::mem::size_of;
use crate::ptr;

use xbox360_sys::xboxkrnl::{self, AllocationType, PageProtection, PoolTag};

const TAG: PoolTag = PoolTag::new(*b"Rstx");

/// The size from which a block is virtual memory of its own. Rounding up to
/// whole pages costs it a fourth at the most.
const LARGE: usize = 256 << 10;
const PAGE: usize = 64 << 10;

/// Whether `alloc` tries virtual memory for the block first. A system module
/// has no such memory.
const fn is_large(layout: &Layout) -> bool {
    cfg!(not(xbox360_system)) && layout.size() >= LARGE && layout.align() < PAGE
}

#[inline]
pub unsafe fn alloc(layout: Layout) -> *mut u8 {
    if is_large(&layout) {
        let block = alloc_pages(layout.size());
        if !block.is_null() {
            return block;
        }
    }
    // SAFETY: the caller upholds the `GlobalAlloc::alloc` contract.
    unsafe { alloc_pool(layout) }
}

/// Whole pages of virtual memory, not zeroed, or null.
fn alloc_pages(size: usize) -> *mut u8 {
    let (mut base, mut size) = (0u32, size as u32);
    let how = AllocationType::RESERVE
        .union(AllocationType::COMMIT)
        .union(AllocationType::NOZERO)
        .union(AllocationType::LARGE_PAGES);
    // SAFETY: both pointers are to live locals, and a base of 0 lets the kernel
    // choose the place.
    let status = unsafe {
        xboxkrnl::NtAllocateVirtualMemory(&mut base, &mut size, how, PageProtection::READWRITE, 0)
    };
    if status.is_success() { ptr::with_exposed_provenance_mut(base as usize) } else { ptr::null_mut() }
}

unsafe fn alloc_pool(layout: Layout) -> *mut u8 {
    let align = layout.align().max(size_of::<u32>());
    // Room to align up past the stored pool address. `Layout` bounds the
    // size, so the sum does not overflow.
    let spare = if is_large(&layout) { align } else { 0 };
    let request = layout.size() + align + size_of::<u32>() + spare;
    // SAFETY: allocating pool memory has no preconditions.
    let base = unsafe { xboxkrnl::ExAllocatePoolWithTag(request as u32, TAG) };
    if base == 0 {
        return ptr::null_mut();
    }
    let mut user = (base as usize + size_of::<u32>()).next_multiple_of(align);
    // The start of a page is how `dealloc` knows virtual memory.
    if is_large(&layout) && user % PAGE == 0 {
        user += align;
    }
    let user = ptr::with_exposed_provenance_mut::<u8>(user);
    // SAFETY: `user - 4` is at or above `base` and inside the block.
    unsafe { user.cast::<u32>().sub(1).write(base) };
    user
}

#[inline]
pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
    if is_large(&layout) && ptr.addr() % PAGE == 0 {
        let (mut base, mut size) = (ptr.expose_provenance() as u32, 0u32);
        // SAFETY: `alloc_pages` reserved the block at this address, and a size
        // of 0 releases all of it.
        unsafe {
            xboxkrnl::NtFreeVirtualMemory(&mut base, &mut size, AllocationType::RELEASE, 0);
        }
        return;
    }
    // SAFETY: `alloc` stored the pool address in the word below `ptr`.
    let base = unsafe { ptr.cast::<u32>().sub(1).read() };
    // SAFETY: `base` is the pool address that `alloc` stored before `ptr`.
    unsafe { xboxkrnl::ExFreePool(base) };
}

#[inline]
pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    // SAFETY: the caller upholds the `GlobalAlloc::realloc` contract.
    unsafe { super::realloc_fallback(ptr, layout, new_size) }
}
