//! The texture fetch constant that describes the front buffer to `VdSwap`.

/// Fetch constant type field of a texture.
const TYPE_TEXTURE: u32 = 2;
/// Surface is tiled.
const TILED: u32 = 1 << 31;
/// Pitch field position, in units of 32 pixels.
const PITCH_SHIFT: u32 = 22;
/// k_8_8_8_8 texel format.
const FORMAT_8_8_8_8: u32 = 6;
/// Endian swap of each 32-bit word, bits 6-7.
const ENDIAN_8_IN_32: u32 = 2 << 6;
/// Height field position of the size dword; width is in bits 0-12.
const HEIGHT_SHIFT: u32 = 13;
/// Dimension field of dword 5: two-dimensional.
const DIMENSION_2D: u32 = 1 << 9;

/// Dword 3: which fetched component each output channel takes, 3 bits each
/// from bit 1. The buffer holds B, G, R, X in address order, so after the
/// swap of [`ENDIAN_8_IN_32`] the components are X, R, G, B: red takes
/// component 1, green 2, blue 3, and alpha is one. All zeros would show
/// component 0 in every channel.
const SWIZZLE_RGB1: u32 = (1 | 2 << 3 | 3 << 6 | 5 << 9) << 1;
/// Bits of dword 1 that hold the base address.
const BASE_ADDRESS: u32 = 0xffff_f000;
/// Width field mask of the size dword, and height mask after the shift.
const SIZE_FIELD: u32 = 0x1fff;
/// Bits 0-5 of dword 1: the texel format.
const FORMAT_FIELD: u32 = 0x3f;
/// Color space of an RGB front buffer.
const COLOR_SPACE_RGB: u32 = 0;

/// The front buffer address, texel format, color space, width and height
/// that `VdSwap` takes beside the fetch constant `constant`.
pub fn swap_arguments(constant: &[u32; 6]) -> [u32; 5] {
    [
        constant[1] & BASE_ADDRESS,
        constant[1] & FORMAT_FIELD,
        COLOR_SPACE_RGB,
        (constant[2] & SIZE_FIELD) + 1,
        (constant[2] >> HEIGHT_SHIFT & SIZE_FIELD) + 1,
    ]
}

/// Six dwords for a `width` x `height` 32 bpp tiled surface at virtual
/// address `base`, `pitch_tiles` tiles wide. `VdSwap` converts the address
/// in dword 1 to physical and copies the constant to fetch constant 15 when
/// the kernel supplies a system command buffer; otherwise it is unused.
pub fn front_buffer(base: u32, pitch_tiles: u32, width: u32, height: u32) -> [u32; 6] {
    [
        TILED | (pitch_tiles << PITCH_SHIFT) | TYPE_TEXTURE,
        base | ENDIAN_8_IN_32 | FORMAT_8_8_8_8,
        (width - 1) | ((height - 1) << HEIGHT_SHIFT),
        SWIZZLE_RGB1,
        0,
        DIMENSION_2D,
    ]
}
