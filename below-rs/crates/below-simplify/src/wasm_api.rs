//! Clean C-ABI exports for `wasm32-unknown-unknown` (+simd128) builds.

#![cfg(target_arch = "wasm32")]

use crate::{simplify_flat, SimplifyOptions};
use std::alloc::{alloc, dealloc, Layout};
use std::cell::RefCell;

thread_local! {
    static LAST_OUT: RefCell<(Vec<u32>, f32)> = const { RefCell::new((Vec::new(), 0.0)) };
}

#[no_mangle]
pub extern "C" fn bs_alloc(bytes: usize) -> *mut u8 {
    if bytes == 0 {
        return std::ptr::null_mut();
    }
    let layout = Layout::from_size_align(bytes, 16).unwrap();
    unsafe { alloc(layout) }
}

#[no_mangle]
pub extern "C" fn bs_dealloc(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() || bytes == 0 {
        return;
    }
    let layout = Layout::from_size_align(bytes, 16).unwrap();
    unsafe { dealloc(ptr, layout) }
}

/// Simplify a mesh from linear WASM memory.
/// Flags bitfield:
/// - bit 0: lock_border (1 = true)
/// - bit 1: permissive (1 = true)
/// - bit 2: strict_page_preservation (1 = true)
/// - bit 3: error_absolute (1 = true)
/// Returns output index count (`new_indices.len()`). Retrieve buffer via `bs_out_ptr()` / `bs_out_error()`.
#[no_mangle]
pub extern "C" fn bs_simplify(
    pos_ptr: *const f32,
    v_count: usize,
    uv_ptr: *const f32,
    page_ptr: *const u32,
    idx_ptr: *const u32,
    idx_count: usize,
    target_tris: usize,
    max_error: f32,
    uv_weight: f32,
    page_weight: f32,
    flags: u32,
) -> usize {
    let positions = unsafe { std::slice::from_raw_parts(pos_ptr, v_count * 3) };
    let uvs = if uv_ptr.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(uv_ptr, v_count * 2) })
    };
    let page_ids = if page_ptr.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(page_ptr, v_count) })
    };
    let indices = unsafe { std::slice::from_raw_parts(idx_ptr, idx_count) };

    let opts = SimplifyOptions {
        lock_border: (flags & 1) != 0,
        permissive: (flags & 2) != 0,
        strict_page_preservation: (flags & 4) != 0,
        error_absolute: (flags & 8) != 0,
        uv_weight,
        page_weight,
        vertex_lock: None,
        threads: 1,
    };

    let (out_idx, err) = simplify_flat(positions, uvs, page_ids, indices, target_tris, max_error, &opts);
    let len = out_idx.len();
    LAST_OUT.with(|cell| {
        *cell.borrow_mut() = (out_idx, err);
    });
    len
}

#[no_mangle]
pub extern "C" fn bs_out_ptr() -> *const u32 {
    LAST_OUT.with(|cell| cell.borrow().0.as_ptr())
}

#[no_mangle]
pub extern "C" fn bs_out_len() -> usize {
    LAST_OUT.with(|cell| cell.borrow().0.len())
}

#[no_mangle]
pub extern "C" fn bs_out_error() -> f32 {
    LAST_OUT.with(|cell| cell.borrow().1)
}

#[no_mangle]
pub extern "C" fn bs_clear_out() {
    LAST_OUT.with(|cell| {
        let mut b = cell.borrow_mut();
        b.0 = Vec::new();
        b.1 = 0.0;
    });
}
