use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroU32;

use xbox360_draw::draw::AddressMode;
use xbox360_draw::dxt::{Dxt1, BLOCK, BLOCK_WORDS};
use xbox360_draw::draw::BlendMode;
use xbox360_draw::draw::ClipRect;
use xbox360_draw::draw::ColorWriteMask;
use xbox360_draw::draw::Depth;
use xbox360_draw::draw::DrawCommand;
use xbox360_draw::draw::DrawList;
use xbox360_draw::draw::Filter;
use xbox360_draw::draw::Rgba8;
use xbox360_draw::draw::Sampler;
use xbox360_draw::draw::TextureId;
use xbox360_draw::draw::TextureMapping;
use xbox360_draw::draw::Vertex;
use xbox360_draw::error::TextureError;
use xbox360_draw::image::AlphaMode;
use xbox360_draw::image::Image;
use xbox360_draw::skin::Pose;
use xbox360_draw::skin::SkinId;
use xbox360_draw::skin::SkinVertex;
use xbox360_draw::texture::MAX_TEXTURE_DIMENSION;
use xbox360_draw::texture::TextureSlots;
use xbox360_draw::texture::TextureStore;
use xbox360_sys::processor;
use xbox360_video::Display;
use xbox360_video::ShaderEpoch;
use xbox360_video::ShaderOwner;
use xbox360_video::memory::Caching;
use xbox360_video::memory::PhysicalBuffer;
use xbox360_video::ring::Ring;
use xbox360_video::ring::type0;
use xbox360_video::ring::type3;

use crate::edram;
use crate::edram::Samples;
use crate::quads::quads;
use crate::shader;
use crate::shader::ShadowOutput;
use crate::shader::TexelConversion;

/// Bytes of each of the two vertex arenas. Triangles are expanded to three
/// vertices of 24 bytes, so one arena holds about 58000 triangles.
const ARENA_BYTES: u32 = 0x0010_0000 * 4;

/// Texture rows are padded to the fetch constant's pitch unit.
const PITCH_TEXELS: u32 = 32;
const TEXEL_BYTES: u32 = 4;
/// Rows of DXT1 blocks are padded to the 256 bytes a linear texture's pitch
/// takes: 32 blocks, 128 texels.
const BLOCK_PITCH_TEXELS: u32 = 128;
/// Allocation granule of physical memory.
const PAGE_BYTES: u32 = 0x1000;
/// Pixels per edge of a tile of the layout that resolves write (as in the
/// front buffers, console-display.md).
const TILE_EDGE: u32 = 32;
const TILE_BYTES: u32 = TILE_EDGE * TILE_EDGE * TEXEL_BYTES;

mod register {
    pub const SCREEN_SCISSOR: u16 = 0x200e;
    pub const WINDOW_OFFSET: u16 = 0x2080;
    pub const WINDOW_SCISSOR: u16 = 0x2081;
    pub const DEPTH_2203: u16 = 0x2203;
    pub const CLIP_CONTROL: u16 = 0x2204;
    pub const SURFACE: u16 = 0x2000;
    pub const MISC_2100: u16 = 0x2100;
    pub const COLOR_MASK: u16 = 0x2104;
    pub const STENCIL_210D: u16 = 0x210d;
    pub const VIEWPORT: u16 = 0x210f;
    pub const DEPTH_CONTROL: u16 = 0x2200;
    pub const BLEND_CONTROL: u16 = 0x2201;
    pub const MODE_CONTROL: u16 = 0x2208;
    pub const BLEND_CONTROL_1: u16 = 0x2209;
    pub const PROGRAM_CONTROL: u16 = 0x2180;
    pub const RESOLVE: u16 = 0x2318;
    pub const RESOLVE_INFO: u16 = 0x231b;
    pub const FETCH_CONSTANTS: u16 = 0x4800;
    /// Pixel float constants follow the 256 vertex constants.
    pub const PIXEL_CONSTANTS: u16 = 0x4400;
    pub const CONSTANTS_5000: u16 = 0x5000;
    /// Added to every vertex index of a draw.
    pub const INDEX_OFFSET: u16 = 0x2102;
    pub const AA_CONFIG: u16 = 0x2301;
    pub const VERTEX_CONTROL: u16 = 0x2302;
    pub const COPY_2007: u16 = 0x2007;
    pub const AA_MASK: u16 = 0x2312;
    pub const MISC_05C8: u16 = 0x05c8;
    pub const MISC_0F01: u16 = 0x0f01;
    pub const FLUSH_0E00: u16 = 0x0e00;
    pub const FLUSH_0E40: u16 = 0x0e40;
    pub const COHERENCY_SIZE: u16 = 0x0a2f;
    pub const COHERENCY_STATUS: u16 = 0x0a31;
}

mod opcode {
    pub const DRAW: u8 = 0x22;
    pub const DRAW_SHORT: u8 = 0x36;
    pub const LOAD_SHADER: u8 = 0x2b;
    pub const STATE_3B: u8 = 0x3b;
    pub const WAIT: u8 = 0x3c;
    pub const RESOLVE_EVENT: u8 = 0x46;
}

/// Blend factors of the blend control register (D3D's D3DBLEND numbers).
#[derive(Clone, Copy)]
#[repr(u32)]
enum BlendFactor {
    Zero = 0,
    One = 1,
    SourceColor = 4,
    SourceAlpha = 6,
    OneMinusSourceAlpha = 7,
}

/// `source * source factor (op) destination * destination factor`.
#[derive(Clone, Copy)]
#[repr(u32)]
enum BlendOperation {
    Add = 0,
    /// Source minus destination.
    Subtract = 1,
    Min = 2,
    Max = 3,
}

/// One channel group of the blend control register: source factor bits
/// 0-4, operation 5-7, destination factor 8-12.
const fn blend_channel(source: BlendFactor, operation: BlendOperation, destination: BlendFactor) -> u32 {
    source as u32 | (operation as u32) << 5 | (destination as u32) << 8
}

/// Blend control register: color channels in bits 0-12, alpha from bit 16.
const fn blend_control(color: u32, alpha: u32) -> u32 {
    color | alpha << 16
}

/// Replaces the target: the clear.
const BLEND_REPLACE: u32 = {
    let replace = blend_channel(BlendFactor::One, BlendOperation::Add, BlendFactor::Zero);
    blend_control(replace, replace)
};

/// Where a pass draws.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Destination {
    Frame,
    /// A render target: the alpha channel takes the source alpha factor
    /// (`BlendMode` documents the arithmetic).
    Target,
}

/// Blend control of each mode (`BlendMode` documents the arithmetic). The
/// pixel programs output premultiplied color for the modes whose source is
/// premultiplied, so the color source factor is one.
fn blend(mode: BlendMode, destination: Destination) -> u32 {
    use BlendFactor::*;
    use BlendOperation::*;
    let alpha_source = match destination {
        Destination::Frame => One,
        Destination::Target => SourceAlpha,
    };
    match mode {
        BlendMode::Normal => blend_control(blend_channel(One, Add, OneMinusSourceAlpha), blend_channel(alpha_source, Add, OneMinusSourceAlpha)),
        BlendMode::Additive => blend_control(blend_channel(One, Add, One), blend_channel(alpha_source, Add, One)),
        BlendMode::Modulate => blend_control(blend_channel(Zero, Add, SourceColor), blend_channel(Zero, Add, SourceAlpha)),
        BlendMode::Min => blend_control(blend_channel(One, Min, One), blend_channel(One, Min, One)),
        BlendMode::Max => blend_control(blend_channel(One, Max, One), blend_channel(One, Max, One)),
        BlendMode::ReverseSubtract => blend_control(blend_channel(One, Subtract, One), blend_channel(alpha_source, Subtract, One)),
    }
}

/// Surface register (0x2000) of a 32 bpp surface `width` pixels wide, as
/// D3D's surface setup (0x921237E0) computes it: the width rounded up to 32
/// in bits 18-31, the samples in bits 16-17 and the EDRAM pitch, the width
/// rounded up to 80, in bits 0-13.
const fn surface_info(width: u32, samples: Samples) -> u32 {
    width.next_multiple_of(32) << 18 | samples.surface_field() | width.next_multiple_of(edram::TILE_WIDTH)
}

/// The rasterizer's setup register, with multisampling on where the surface
/// has it (bit 15).
const fn setup_control(samples: Samples) -> u32 {
    value::SETUP_CONTROL | (samples.multisampled() as u32) << 15
}

/// Values of registers and packets as D3D writes them for 2D drawing, from
/// captured command streams (xenos-gpu.md). Where a field's meaning is
/// known it is built from named parts.
mod value {
    /// Screen scissor, top left and bottom right: never narrows the window
    /// scissor, as D3D leaves it.
    pub const SCREEN_SCISSOR: [u32; 2] = [0, 8192 << 16 | 8192];
    pub const MISC_05C8: u32 = 0x0002_0000;
    pub const MISC_0F01: u32 = 0x0000_200e;
    pub const MISC_2100_DRAW: u32 = 0x00ff_ffff;
    pub const MISC_2100_RESOLVE: u32 = 0x0000_ffff;
    pub const STENCIL_210D: u32 = 0x00ff_ff00;
    /// Register 0x210E, the alpha reference as a float. D3D's default is 0;
    /// xshell writes 8/255.
    pub const ALPHA_REFERENCE: u32 = 0;
    /// Depth and stencil test off.
    pub const DEPTH_CONTROL_2D: u32 = 0x0070_0730;
    /// Depth test on, passing what is not behind (bit 1, with the compare in
    /// bits 4-6 as above); bit 2 writes the depth.
    pub const DEPTH_CONTROL_TEST: u32 = DEPTH_CONTROL_2D | 1 << 1;
    pub const DEPTH_CONTROL_WRITE: u32 = DEPTH_CONTROL_TEST | 1 << 2;
    /// Writes the depth of every pixel: compare "always".
    pub const DEPTH_CONTROL_CLEAR: u32 = DEPTH_CONTROL_WRITE | 7 << 4;
    /// Color control with bits 0-2 and bit 3 at the defaults of the D3D
    /// render states that write them (7 and 0). With xshell's 0x8700000E
    /// and its reference of 8/255 the GPU left out the pixels whose alpha
    /// was below 8/255, which removed the faint edges of gradients.
    pub const COLOR_CONTROL: u32 = 0x8700_0007;
    pub const CLIP_CONTROL: u32 = 0x0001_0000;
    pub const SETUP_CONTROL: u32 = 0x0001_0000;
    /// Vertex positions are in pixels: no viewport transform.
    pub const VIEWPORT_TRANSFORM_PIXELS: u32 = 0x300;
    /// PA_SU_VTX_CNTL: the pixel's center (bit 0, at .5 where set), rounding
    /// to even (bits 1-2) and sixteenths of a pixel (bits 3-5), as the SDK's
    /// `d3d9gpu.h` lays it out. With centers on whole numbers, as Direct3D 9
    /// has them, samples above the first row and left of the first column are
    /// outside a rectangle from the edge, so with more than one sample that
    /// row and column show what the EDRAM held before.
    pub const PIXEL_CENTERS_AT_HALF: u32 = 1 | 2 << 1;
    /// The same as Direct3D leaves it, for whatever draws after a frame.
    pub const PIXEL_CENTERS_AT_WHOLE: u32 = 2 << 1;
    /// SQ_CONTEXT_MISC while drawing: every value the pixel program reads is
    /// taken at the middle of the samples covered. At the pixel's centre,
    /// which with several samples may lie outside the triangle, it would be
    /// carried past the triangle's edge.
    const CONTEXT_CENTROIDS_ONLY: u32 = 0;
    /// Program control for the vertex and pixel programs of `shader`: vertex
    /// registers r0-r2, pixel registers r0-r3, two vertex exports.
    pub const PROGRAM_CONTROL_DRAW: [u32; 3] = [0x1011_0302, CONTEXT_CENTROIDS_ONLY, 0x0001_0003];
    /// As for drawing, with the vertex program's highest register in the low
    /// bits raised to the skin program's.
    pub const PROGRAM_CONTROL_SKIN: [u32; 3] = [0x1011_0300 | (crate::shader::SKIN_REGISTERS - 1), CONTEXT_CENTROIDS_ONLY, 0x0001_0003];
    /// Program control for the resolve's vertex program: registers r0-r2,
    /// no exports, no pixel program; and no context settings.
    pub const PROGRAM_CONTROL_RESOLVE: [u32; 2] = [0x0001_0002, 0];
    /// Coherency actions over the memory a resolve wrote, as xsdk asks.
    pub const COHERENCY_RESOLVE: u32 = 0x0300_0100;
    pub const CONSTANTS_5000_DRAW: [u32; 3] = [0, 0x0002_5000, 0];
    pub const AA_MASK: u32 = 0xffff;
    /// Payloads of packet 0x3B at frame start, before the resolve and at
    /// the end of a frame.
    pub const STATE_3B_FRAME: u32 = 0x300;
    pub const STATE_3B_RESOLVE: u32 = 0x100;
    pub const STATE_3B_END: u32 = 0x7fff;
    pub const RESOLVE_CONTROL: u32 = 0x0010_0000;
    /// Destination format of the resolve: tiled 8:8:8:8 as the scanout reads.
    pub const RESOLVE_DESTINATION_FORMAT: u32 = 0x0100_0300;
    pub const RESOLVE_EVENT: u32 = 6;
    pub const COHERENCY_START: u32 = 0x0001_0000;
    /// Drop what the vertex and texture caches hold of a range, as D3D does
    /// before drawing from memory the CPU has rewritten.
    pub const COHERENCY_FETCH_CACHES: u32 = 0x0300_0000;
    pub const COHERENCY_RANGE: [u32; 2] = [0, 0x1000];
    pub const COHERENCY_BUSY: u32 = 0x8000_0000;
    pub const WAIT_INTERVAL: u32 = 8;
    /// Two of a slot's three vertex fetch constants are unused; D3D leaves
    /// these values in them.
    pub const UNUSED_VERTEX_FETCH: [u32; 2] = [1, 0];
}

/// Fields of fetch constants.
mod fetch {
    /// Type field of a vertex fetch constant (dword 0, bits 0-1).
    pub const TYPE_VERTEX: u32 = 3;
    /// Type field of a texture fetch constant.
    pub const TYPE_TEXTURE: u32 = 2;
    /// Endian field: swap the bytes of each 16-bit word.
    pub const ENDIAN_8_IN_16: u32 = 1;
    /// Texture dword 1: format DXT1.
    pub const FORMAT_DXT1: u32 = 18;
    /// The four swizzle fields of texture dword 3, and their value that
    /// passes each channel through in place.
    pub const SWIZZLE_MASK: u32 = 0xfff << 1;
    pub const SWIZZLE_IN_ORDER: u32 = (1 << 3 | 2 << 6 | 3 << 9) << 1;
    /// Endian field: swap the bytes of each 32-bit word.
    pub const ENDIAN_8_IN_32: u32 = 2;
    /// Endian field: bytes in memory order.
    pub const ENDIAN_NONE: u32 = 0;
    /// Texture dword 0: the texels are tiled.
    pub const TILED: u32 = 1 << 31;
    /// Vertex fetch constant dword 1 flag as D3D writes it.
    pub const VERTEX_FLAGS: u32 = 0x1000_0000;
    /// Vertex data size in dwords, bits 2-25 of dword 1.
    pub const VERTEX_SIZE_SHIFT: u32 = 2;
    /// Texture dword 1: format 8:8:8:8 (6) with the 8-in-32 swap in bits 6-7.
    pub const FORMAT_8_8_8_8: u32 = 6;
    pub const ENDIAN_SHIFT: u32 = 6;
    pub const PITCH_SHIFT: u32 = 22;
    pub const CLAMP_U_SHIFT: u32 = 10;
    pub const CLAMP_V_SHIFT: u32 = 13;
    pub const HEIGHT_SHIFT: u32 = 13;
    /// Texture dword 3 as D3D writes it, filters point.
    pub const SAMPLING_BASE: u32 = 0x0100_0c14;
    pub const MAG_FILTER_SHIFT: u32 = 19;
    pub const MIN_FILTER_SHIFT: u32 = 21;
    /// Texture dword 5: two-dimensional.
    pub const DIMENSION_2D: u32 = 0x200;
}

/// Texture coordinate clamp field of a texture fetch constant.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Clamp {
    Wrap = 0,
    Mirror = 1,
    ClampToEdge = 2,
}

/// Filter fields of a texture fetch constant.
#[derive(Clone, Copy)]
#[repr(u32)]
enum TextureFilter {
    Point = 0,
    Linear = 1,
}

/// Mode control register.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Mode {
    Draw = 4,
    Copy = 6,
}

/// Primitive type field of draw packets.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Primitive {
    TriangleList = 4,
    RectList = 8,
    /// D3D's `D3DPT_QUADLIST`.
    QuadList = 13,
}

/// Texture coordinate of the center of a radial gradient on both axes.
const RADIAL_CENTER: f32 = 0.5;

/// Corners of the resolve rect list.
const RESOLVE_CORNERS: u32 = 3;
/// Dwords per corner of the packed copy of the resolve rect: position x, y.
const PACKED_CORNER_DWORDS: u32 = 2;
/// Draw vertices of arena space that one resolve takes, for its corners.
const RESOLVE_ARENA_VERTICES: usize = (RESOLVE_CORNERS * PACKED_CORNER_DWORDS).div_ceil(shader::VERTEX_DWORDS) as usize;
/// Value written to the flush registers after a resolve.
const FLUSH: u32 = 1;
/// Vertices of the clear rect (two triangles).
const CLEAR_VERTICES: usize = 6;

/// Size dword of a vertex fetch constant for `dwords` of vertex data.
const fn vertex_fetch_size(dwords: u32) -> u32 {
    fetch::VERTEX_FLAGS | dwords << fetch::VERTEX_SIZE_SHIFT | fetch::ENDIAN_8_IN_32
}

/// Vertex index source of draw packets: generated from 0.
const INDEX_SOURCE_AUTO: u32 = 2;

/// Control dword of a draw packet.
const fn draw_control(count: u32, primitive: Primitive) -> u32 {
    count << 16 | INDEX_SOURCE_AUTO << 6 | primitive as u32
}

/// Shader kind of the shader load packet.
#[derive(Clone, Copy)]
#[repr(u32)]
enum ShaderKind {
    Vertex = 0,
    Pixel = 1,
}

/// Wait packet function: compare a register for equality.
const WAIT_REGISTER_EQUAL: u32 = 3;

/// Largest scissor coordinate.
const SCISSOR_MAX: i32 = 0x3fff;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuError {
    /// No physical memory for the vertex arenas or a texture.
    OutOfMemory,
    /// A frame has more triangles than a vertex arena holds.
    TooManyTriangles { triangles: usize },
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfMemory => f.write_str("out of physical memory for GPU data"),
            Self::TooManyTriangles { triangles } => write!(f, "{triangles} triangles exceed the vertex arena"),
        }
    }
}

impl core::error::Error for GpuError {}

/// A texture in GPU memory.
struct Texture {
    width: u32,
    height: u32,
    texels: Texels,
}

/// The texels of a [`Texture`].
enum Texels {
    /// From a premultiplied image.
    Premultiplied {
        image: Image,
        pitch: u32,
        premultiplied: PhysicalBuffer,
        /// The unpremultiplied texels, made on first use by a straight-source
        /// blend mode.
        straight: Option<PhysicalBuffer>,
    },
    /// From a straight image.
    Straight { pitch: u32, buffer: PhysicalBuffer },
    /// Opaque DXT1 blocks.
    Blocks { pitch: u32, buffer: PhysicalBuffer },
    /// A render target: texels as a resolve writes them, transparent black
    /// until one does. A scene target is drawn with a depth buffer and holds
    /// premultiplied texels, another straight ones.
    Target { pitch_tiles: u32, buffer: PhysicalBuffer, scene: bool },
}

/// How texels are laid out in memory.
#[derive(Clone, Copy)]
enum TexelLayout {
    /// Rows of CPU words 0xAARRGGBB, `pitch` texels apart.
    Linear { pitch: u32 },
    /// Tiles of [`TILE_EDGE`] texels, `pitch_tiles` per row, as a resolve
    /// with destination format [`value::RESOLVE_DESTINATION_FORMAT`] writes
    /// them: bytes B, G, R, A in address order.
    Tiled { pitch_tiles: u32 },
    /// Rows of DXT1 blocks, their words big-endian, `pitch` texels apart.
    Blocks { pitch: u32 },
}

/// Where a draw samples a texture and what its pixel program does with
/// each filtered texel.
#[derive(Clone, Copy)]
struct TextureSource {
    address: u32,
    layout: TexelLayout,
    conversion: TexelConversion,
}

impl Texture {
    fn new(image: Image) -> Result<Self, TextureError> {
        let (width, height) = (image.width().get(), image.height().get());
        let pitch = width.next_multiple_of(PITCH_TEXELS);
        let texels = match image.alpha_mode() {
            AlphaMode::Premultiplied => {
                let premultiplied = upload(&image, pitch, |pixel| pixel)?;
                Texels::Premultiplied { image, pitch, premultiplied, straight: None }
            }
            AlphaMode::Straight => Texels::Straight { pitch, buffer: upload(&image, pitch, |pixel| pixel)? },
        };
        Ok(Self { width, height, texels })
    }

    fn compressed(picture: &Dxt1) -> Result<Self, TextureError> {
        let (width, height) = (picture.width().get(), picture.height().get());
        let pitch = width.next_multiple_of(BLOCK_PITCH_TEXELS);
        let buffer = upload_blocks(picture, pitch)?;
        Ok(Self { width, height, texels: Texels::Blocks { pitch, buffer } })
    }

    fn target(width: NonZeroU32, height: NonZeroU32, scene: bool) -> Result<Self, TextureError> {
        let (width, height) = (width.get(), height.get());
        let too_large = TextureError::TooLarge { width, height, max: MAX_TEXTURE_DIMENSION };
        if width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION {
            return Err(too_large);
        }

        let pitch_tiles = width.div_ceil(TILE_EDGE);
        // A scene is drawn in one piece, with its depth after its color.
        let whole = Surface { width: pitch_tiles * TILE_EDGE, height: height.next_multiple_of(TILE_EDGE), depth: scene, samples: Samples::One };
        if scene && whole.edram_tiles() > edram::TILES {
            return Err(too_large);
        }
        let bytes = pitch_tiles * height.div_ceil(TILE_EDGE) * TILE_BYTES;
        let mut buffer = PhysicalBuffer::new(bytes, Caching::WriteCombined).ok_or(too_large)?;
        buffer.words().fill(0);

        Ok(Self { width, height, texels: Texels::Target { pitch_tiles, buffer, scene } })
    }

    fn is_target(&self) -> bool {
        matches!(self.texels, Texels::Target { .. })
    }

    fn target_layout(&self) -> Option<TargetLayout> {
        let Texels::Target { pitch_tiles, buffer, scene } = &self.texels else {
            return None;
        };

        let width = *pitch_tiles * TILE_EDGE;
        let height = self.height.next_multiple_of(TILE_EDGE);
        Some(TargetLayout { width, height, pitch_tiles: *pitch_tiles, address: buffer.physical().0, scene: *scene })
    }

    /// Straight texels are filtered first and premultiplied by the pixel
    /// program for the modes whose source is premultiplied.
    fn source(&mut self, mode: BlendMode) -> Result<TextureSource, TextureError> {
        let straight_source = mode.uses_straight_source();
        let straight_conversion = if straight_source { TexelConversion::Unchanged } else { TexelConversion::Premultiply };
        let (buffer, layout, conversion) = match &mut self.texels {
            Texels::Premultiplied { image, pitch, premultiplied, straight } => {
                let buffer = match (straight_source, straight) {
                    (false, _) => &*premultiplied,
                    (true, Some(buffer)) => &*buffer,
                    (true, straight) => &*straight.insert(upload(image, *pitch, unpremultiply)?),
                };
                (buffer, TexelLayout::Linear { pitch: *pitch }, TexelConversion::Unchanged)
            }
            Texels::Straight { pitch, buffer } => (&*buffer, TexelLayout::Linear { pitch: *pitch }, straight_conversion),
            // Opaque texels read the same either way.
            Texels::Blocks { pitch, buffer } => (&*buffer, TexelLayout::Blocks { pitch: *pitch }, TexelConversion::Unchanged),
            Texels::Target { pitch_tiles, buffer, scene } => {
                let conversion = if *scene { TexelConversion::Unchanged } else { straight_conversion };
                (&*buffer, TexelLayout::Tiled { pitch_tiles: *pitch_tiles }, conversion)
            }
        };

        Ok(TextureSource { address: buffer.physical().0, layout, conversion })
    }

    /// Any existing representation; alpha is identical in each one.
    fn alpha_source(&self) -> TextureSource {
        let (buffer, layout) = match &self.texels {
            Texels::Premultiplied { pitch, premultiplied, .. } => {
                (&*premultiplied, TexelLayout::Linear { pitch: *pitch })
            }
            Texels::Straight { pitch, buffer } => {
                (&*buffer, TexelLayout::Linear { pitch: *pitch })
            }
            Texels::Blocks { pitch, buffer } => (&*buffer, TexelLayout::Blocks { pitch: *pitch }),
            Texels::Target { pitch_tiles, buffer, .. } => {
                (&*buffer, TexelLayout::Tiled { pitch_tiles: *pitch_tiles })
            }
        };
        TextureSource {
            address: buffer.physical().0,
            layout,
            conversion: TexelConversion::Unchanged,
        }
    }
}

fn upload(image: &Image, pitch: u32, convert: impl Fn(Rgba8) -> Rgba8) -> Result<PhysicalBuffer, TextureError> {
    let width = image.width().get();
    let height = image.height().get();
    let bytes = (pitch * height * TEXEL_BYTES).next_multiple_of(PAGE_BYTES);
    let too_large = TextureError::TooLarge { width, height, max: MAX_TEXTURE_DIMENSION };
    let mut buffer = PhysicalBuffer::new(bytes, Caching::WriteCombined).ok_or(too_large)?;
    let words = buffer.words();
    for (row, source) in image.pixels().chunks_exact(width as usize).enumerate() {
        let start = row * pitch as usize;
        for (texel, &pixel) in words[start..start + width as usize].iter_mut().zip(source) {
            *texel = argb(convert(pixel));
        }
    }
    Ok(buffer)
}

/// Copies DXT1 blocks to physical memory, a pair of words at a time: the
/// processor writes them big-endian and the GPU reads them with its 8-in-16
/// swap.
fn upload_blocks(picture: &Dxt1, pitch: u32) -> Result<PhysicalBuffer, TextureError> {
    let (width, height) = (picture.width().get(), picture.height().get());
    let too_large = TextureError::TooLarge { width, height, max: MAX_TEXTURE_DIMENSION };
    if width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION {
        return Err(too_large);
    }
    let row = (width / BLOCK) as usize * BLOCK_WORDS / 2;
    let stride = (pitch / BLOCK) as usize * BLOCK_WORDS / 2;
    let bytes = (stride as u32 * (height / BLOCK) * TEXEL_BYTES).next_multiple_of(PAGE_BYTES);
    let mut buffer = PhysicalBuffer::new(bytes, Caching::WriteCombined).ok_or(too_large)?;
    let words = buffer.words();
    for (at, source) in picture.words().chunks_exact(row * 2).enumerate() {
        let start = at * stride;
        for (out, pair) in words[start..start + row].iter_mut().zip(source.chunks_exact(2)) {
            *out = u32::from(pair[0]) << 16 | u32::from(pair[1]);
        }
    }
    Ok(buffer)
}

/// `Rgba8` (red in the low byte) as the CPU word 0xAARRGGBB the GPU reads
/// with its 8-in-32 swap.
const fn argb(pixel: Rgba8) -> u32 {
    let value = pixel.0;
    (value & 0xff00_ff00) | ((value >> 16) & 0xff) | ((value & 0xff) << 16)
}

/// Straight color of a premultiplied pixel; zero alpha gives zero.
fn unpremultiply(pixel: Rgba8) -> Rgba8 {
    let alpha = pixel.0 >> 24;
    if alpha == 0 {
        return Rgba8(0);
    }
    let channel = |shift: u32| (((pixel.0 >> shift) & 0xff) * 255 + alpha / 2) / alpha;
    Rgba8(channel(0).min(255) | channel(8).min(255) << 8 | channel(16).min(255) << 16 | alpha << 24)
}

/// Texture fetch constant of a 2D texture.
fn texture_fetch_constant(source: TextureSource, width: u32, height: u32, sampler: Sampler) -> [u32; 6] {
    let clamp_of = |mode: AddressMode| match mode {
        AddressMode::Wrap => Clamp::Wrap,
        AddressMode::Mirror => Clamp::Mirror,
        AddressMode::Clamp => Clamp::ClampToEdge,
    } as u32;
    let clamp = clamp_of(sampler.address_u) << fetch::CLAMP_U_SHIFT | clamp_of(sampler.address_v) << fetch::CLAMP_V_SHIFT;
    let filter = match sampler.filter {
        Filter::Nearest => TextureFilter::Point,
        Filter::Linear => TextureFilter::Linear,
    } as u32;
    let filters = filter << fetch::MAG_FILTER_SHIFT | filter << fetch::MIN_FILTER_SHIFT;
    // D3D's resolve (0x92134FF0) writes the destination texture's endian
    // field into the resolve's destination format, so tiled texels are
    // fetched with the endian of `RESOLVE_DESTINATION_FORMAT`: none.
    let linear = |pitch: u32| (pitch / PITCH_TEXELS) << fetch::PITCH_SHIFT;
    let (layout, format, sampling) = match source.layout {
        TexelLayout::Linear { pitch } => (linear(pitch), fetch::ENDIAN_8_IN_32 << fetch::ENDIAN_SHIFT | fetch::FORMAT_8_8_8_8, fetch::SAMPLING_BASE),
        TexelLayout::Tiled { pitch_tiles } => (fetch::TILED | pitch_tiles << fetch::PITCH_SHIFT, fetch::ENDIAN_NONE << fetch::ENDIAN_SHIFT | fetch::FORMAT_8_8_8_8, fetch::SAMPLING_BASE),
        // A block decodes with red first, where the words of the others have
        // blue first.
        TexelLayout::Blocks { pitch } => (linear(pitch), fetch::ENDIAN_8_IN_16 << fetch::ENDIAN_SHIFT | fetch::FORMAT_DXT1, fetch::SAMPLING_BASE & !fetch::SWIZZLE_MASK | fetch::SWIZZLE_IN_ORDER),
    };
    [
        layout | clamp | fetch::TYPE_TEXTURE,
        source.address | format,
        (width - 1) | (height - 1) << fetch::HEIGHT_SHIFT,
        sampling | filters,
        0,
        fetch::DIMENSION_2D,
    ]
}

const fn float(value: f32) -> u32 {
    value.to_bits()
}


/// Vertex data of a frame in an arena, in the vertex shader's layout.
struct Arena<'a> {
    words: &'a mut [u32],
    written: usize,
}

impl Arena<'_> {
    fn push(&mut self, vertex: &Vertex, depth: f32) {
        let words = &mut self.words[self.written..self.written + shader::VERTEX_DWORDS as usize];
        words[0] = vertex.position[0].to_bits();
        words[1] = vertex.position[1].to_bits();
        words[2] = depth.to_bits();
        words[3] = vertex.uv[0].to_bits();
        words[4] = vertex.uv[1].to_bits();
        words[5] = vertex.color.0;
        self.written += shader::VERTEX_DWORDS as usize;
    }

    /// Writes the corners of a resolve rect list as bare positions, padded
    /// to whole draw vertices, and returns their byte offset in the arena.
    fn push_packed_corners(&mut self, corners: [[f32; 2]; RESOLVE_CORNERS as usize]) -> u32 {
        let start = self.written;
        for (index, value) in corners.iter().flatten().enumerate() {
            self.words[start + index] = value.to_bits();
        }
        self.written += RESOLVE_ARENA_VERTICES * shader::VERTEX_DWORDS as usize;
        (start * 4) as u32
    }

    fn vertex_count(&self) -> usize {
        self.written / shader::VERTEX_DWORDS as usize
    }
}

/// Writes packets into the ring, one reservation each, so the ring wraps
/// only between packets.
struct Commands<'r> {
    ring: &'r mut Ring,
}

impl Commands<'_> {
    fn emit(&mut self, header: u32, prefix: &[u32], payload: &[u32]) {
        let length = 1 + prefix.len() + payload.len();
        let words = self.ring.reserve(length as u32);
        words[0] = header;
        words[1..=prefix.len()].copy_from_slice(prefix);
        words[1 + prefix.len()..].copy_from_slice(payload);
        self.ring.commit(length as u32);
    }

    fn registers(&mut self, first: u16, values: &[u32]) {
        self.emit(type0(first, values.len() as u32), &[], values);
    }

    fn packet(&mut self, code: u8, payload: &[u32]) {
        self.emit(type3(code, payload.len() as u32), &[], payload);
    }

    fn shader(&mut self, kind: ShaderKind, program: &[u32]) {
        self.emit(type3(opcode::LOAD_SHADER, program.len() as u32 + 2), &[kind as u32, program.len() as u32], program);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PixelProgram {
    Texture { mapping: TextureMapping, conversion: TexelConversion },
    Shadow(ShadowOutput),
    Color,
}

/// A textured pixel program for each texel conversion.
struct ConversionPrograms {
    unchanged: Vec<u32>,
    premultiply: Vec<u32>,
}

impl ConversionPrograms {
    fn new(program: fn(TexelConversion) -> Vec<u32>) -> Self {
        Self { unchanged: program(TexelConversion::Unchanged), premultiply: program(TexelConversion::Premultiply) }
    }

    fn program(&self, conversion: TexelConversion) -> &[u32] {
        match conversion {
            TexelConversion::Unchanged => &self.unchanged,
            TexelConversion::Premultiply => &self.premultiply,
        }
    }
}

/// The shadow program for each source color representation.
struct ShadowPrograms {
    premultiplied: Vec<u32>,
    straight: Vec<u32>,
}

/// Unused vertices ahead of a skin's own. The GPU reuses transformed vertices
/// by index, so a skin's indices start past those of the clear drawn before
/// it.
const SKIN_PAD: u32 = 64;
/// Most vertices of a skin.
const MAX_SKIN_VERTICES: u32 = 1 << 20;

/// The vertices of a skin in GPU memory, behind [`SKIN_PAD`] unused ones.
struct SkinMesh {
    buffer: PhysicalBuffer,
    vertices: u32,
}

impl SkinMesh {
    fn new(vertices: &[SkinVertex]) -> Result<Self, TextureError> {
        let count = u32::try_from(vertices.len()).unwrap_or(u32::MAX);
        let too_large = TextureError::TooLarge { width: count, height: 1, max: MAX_SKIN_VERTICES };
        if count > MAX_SKIN_VERTICES {
            return Err(too_large);
        }
        let stride = shader::SKIN_VERTEX_DWORDS as usize;
        let bytes = ((SKIN_PAD + count) as usize * stride * 4).next_multiple_of(PAGE_BYTES as usize) as u32;
        let mut buffer = PhysicalBuffer::new(bytes, Caching::WriteCombined).ok_or(too_large)?;
        let words = buffer.words();
        words.fill(0);
        for (words, vertex) in words[SKIN_PAD as usize * stride..].chunks_exact_mut(stride).zip(vertices) {
            let floats = vertex.position.iter().chain(&vertex.normal).chain(&vertex.uv);
            for (word, value) in words.iter_mut().zip(floats) {
                *word = value.to_bits();
            }
            words[8] = vertex.color.0;
            // The program counts joints from 1; entry 0 of a pose holds its
            // parameters, which an unused influence must not read.
            let joints = core::array::from_fn(|i| if vertex.weights[i] == 0 { 1 } else { vertex.joints[i].saturating_add(1) });
            words[9] = u32::from_le_bytes(joints);
            words[10] = u32::from_le_bytes(vertex.weights);
        }
        Ok(Self { buffer, vertices: count })
    }

    fn dwords(&self) -> u32 {
        (SKIN_PAD + self.vertices) * shader::SKIN_VERTEX_DWORDS
    }
}

/// Where a pose is in the frame's arena.
#[derive(Clone, Copy)]
struct PoseBlock {
    address: u32,
    dwords: u32,
}

/// The dwords a pose takes in the arena.
fn pose_dwords(pose: &Pose) -> usize {
    (pose.joints.len() + 1) * shader::POSE_ENTRY_DWORDS as usize
}

/// Writes `pose` as the skin program reads it.
fn write_pose(words: &mut [u32], pose: &Pose) {
    let light = pose.lighting;
    let parameters = [
        pose.center[0],
        pose.center[1],
        pose.near_depth,
        light.rim,
        light.direction[0],
        light.direction[1],
        light.direction[2],
        light.ambient,
        pose.normal_scale[0],
        pose.normal_scale[1],
        pose.normal_scale[2],
        light.diffuse,
    ];
    let joints = pose.joints.iter().flatten().flatten();
    for (word, value) in words.iter_mut().zip(parameters.iter().chain(joints)) {
        *word = value.to_bits();
    }
}

/// Where a draw's vertices are.
#[derive(Clone, Copy)]
enum VertexSource {
    /// Vertices of the frame's arena, from `first`.
    Arena { address: u32, first: usize },
    /// Vertices of a skin, from `first` past its padding, posed.
    Skin { address: u32, dwords: u32, first: u32, pose: PoseBlock },
}

/// GPU renderer and texture store.
///
/// A program that sends its frames from another thread than the one that makes
/// its textures takes the two apart with [`Gpu::split`].
pub struct Gpu {
    textures: Textures,
    renderer: Renderer,
}

/// The textures and skins as the program makes them. Their memory is written
/// here; a [`Renderer`] learns of them from [`Textures::take_changes`].
#[derive(Default)]
pub struct Textures {
    /// The ids given out, and whether each is a render target.
    textures: TextureSlots<bool>,
    skins: TextureSlots<()>,
    changes: Changes,
}

/// What [`Textures`] has made and destroyed, for a [`Renderer`] to take over.
#[derive(Default)]
pub struct Changes(Vec<Change>);

enum Change {
    Texture(TextureId, Texture),
    NoTexture(TextureId),
    Skin(TextureId, SkinMesh),
    NoSkin(TextureId),
}

/// Sends frames to the GPU, drawing with the textures it has been given.
pub struct Renderer {
    textures: TextureSlots<Texture>,
    skins: TextureSlots<SkinMesh>,
    arenas: [PhysicalBuffer; 2],
    frame: usize,
    /// Texture memory changed since the last frame: the GPU's caches must
    /// be made coherent before it samples.
    textures_changed: bool,
    /// Textures replaced or destroyed, with the number of frames submitted
    /// when they were retired; frames up to then may still sample them.
    retired: Vec<(usize, Texture)>,
    /// Skins destroyed, kept as textures are.
    retired_skins: Vec<(usize, SkinMesh)>,
    /// The programs the GPU holds, valid for the display's shader epoch, so
    /// that unchanged programs are not loaded again.
    loaded: Option<LoadedPrograms>,
    owner: ShaderOwner,
    vertex_program: Vec<u32>,
    skin_program: Vec<u32>,
    resolve_program: Vec<u32>,
    textured_programs: ConversionPrograms,
    radial_programs: ConversionPrograms,
    shadow_programs: ShadowPrograms,
    color_program: Vec<u32>,
    /// Samples of each pixel of the frame. Render targets have one.
    samples: Samples,
    /// Draw commands go as quad lists, cut as this says.
    quads: Option<QuadSplit>,
}

/// Along which diagonal the GPU cuts the quad `a b c d` of a quad list into
/// its two triangles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuadSplit {
    /// Into `a b c` and `a c d`.
    FirstThird,
    /// Into `a b d` and `b c d`.
    SecondFourth,
}

#[derive(Clone, Copy)]
struct LoadedPrograms {
    epoch: ShaderEpoch,
    pixel: Option<PixelProgram>,
}

impl Gpu {
    pub fn new() -> Result<Self, GpuError> {
        Ok(Self { textures: Textures::default(), renderer: Renderer::new()? })
    }

    /// The textures and the renderer on their own, to be used from different
    /// threads. Hand each frame's [`Changes`] to the renderer before the frame.
    pub fn split(mut self) -> (Textures, Renderer) {
        self.renderer.apply(self.textures.take_changes());
        (self.textures, self.renderer)
    }

    /// See [`Renderer::set_quads`].
    pub fn set_quads(&mut self, quads: Option<QuadSplit>) {
        self.renderer.set_quads(quads);
    }

    /// See [`Renderer::set_samples`].
    pub fn set_samples(&mut self, samples: Samples) {
        self.renderer.set_samples(samples);
    }

    /// See [`Renderer::render`].
    pub fn render(&mut self, display: &mut Display, list: &DrawList) -> Result<(), GpuError> {
        self.renderer.apply(self.textures.take_changes());
        self.renderer.render(display, list)
    }

    /// See [`Renderer::render_unshown`].
    pub fn render_unshown(&mut self, display: &mut Display, list: &DrawList) -> Result<(), GpuError> {
        self.renderer.apply(self.textures.take_changes());
        self.renderer.render_unshown(display, list)
    }
}

impl Textures {
    /// What has changed since the last call, in order.
    pub fn take_changes(&mut self) -> Changes {
        if !self.changes.0.is_empty() {
            // The texels are write-combined: they must reach memory before
            // another processor can submit draws that read them.
            processor::sync();
        }
        core::mem::take(&mut self.changes)
    }

    fn add(&mut self, texture: Texture) -> Result<TextureId, TextureError> {
        let id = self.textures.insert(texture.is_target())?;
        self.changes.0.push(Change::Texture(id, texture));
        Ok(id)
    }
}

impl Renderer {
    fn new() -> Result<Self, GpuError> {
        let arena = || PhysicalBuffer::new(ARENA_BYTES, Caching::WriteCombined).ok_or(GpuError::OutOfMemory);
        Ok(Self {
            textures: TextureSlots::new(),
            skins: TextureSlots::new(),
            arenas: [arena()?, arena()?],
            frame: 0,
            textures_changed: false,
            retired: Vec::new(),
            retired_skins: Vec::new(),
            loaded: None,
            owner: ShaderOwner::new(),
            vertex_program: shader::vertex_program(),
            skin_program: shader::skin_vertex_program(),
            resolve_program: shader::resolve_vertex_program(),
            textured_programs: ConversionPrograms::new(shader::textured_pixel_program),
            radial_programs: ConversionPrograms::new(shader::radial_pixel_program),
            shadow_programs: ShadowPrograms {
                premultiplied: shader::shadow_pixel_program(ShadowOutput::Premultiplied),
                straight: shader::shadow_pixel_program(ShadowOutput::Straight),
            },
            color_program: shader::color_pixel_program(),
            samples: Samples::One,
            quads: Some(QuadSplit::FirstThird),
        })
    }

    /// Takes over what the textures' owner changed. Call it with the GPU done
    /// with earlier frames, or before the next one is sent: what it replaces is
    /// freed when that frame is drawn.
    pub fn apply(&mut self, changes: Changes) {
        for change in changes.0 {
            match change {
                Change::Texture(id, texture) => {
                    if let Some(old) = self.textures.place(id, texture) {
                        self.retired.push((self.frame, old));
                    }
                }
                Change::NoTexture(id) => {
                    if let Some(old) = self.textures.take(id) {
                        self.retired.push((self.frame, old));
                    }
                }
                Change::Skin(id, mesh) => {
                    if let Some(old) = self.skins.place(id, mesh) {
                        self.retired_skins.push((self.frame, old));
                    }
                }
                Change::NoSkin(id) => {
                    if let Some(old) = self.skins.take(id) {
                        self.retired_skins.push((self.frame, old));
                    }
                }
            }
            self.textures_changed = true;
        }
    }

    /// Draws flat and mesh commands as quad lists, which store two thirds as
    /// many vertices as triangle lists, or with `None` as triangle lists. The
    /// split has to be the GPU's: with the other one, shapes that are not
    /// parallelograms come out wrong. The console cuts
    /// [`QuadSplit::FirstThird`], which is what is used at first. Xenia Canary
    /// cuts [`QuadSplit::SecondFourth`].
    pub fn set_quads(&mut self, quads: Option<QuadSplit>) {
        self.quads = quads;
    }

    /// Draws the frames that follow with `samples` of each pixel, which
    /// smooths the edges of triangles. Render targets keep one.
    pub fn set_samples(&mut self, samples: Samples) {
        self.samples = samples;
    }

    /// Render `list` and flip `display` to it at the next vertical blank.
    /// Target passes are drawn first, each into EDRAM and resolved into its
    /// target. Commands whose texture does not exist draw nothing, as in
    /// every backend.
    pub fn render(&mut self, display: &mut Display, list: &DrawList) -> Result<(), GpuError> {
        self.draw_frame(display, list)?;
        display.present_gpu_frame();
        Ok(())
    }

    /// As [`Self::render`] without the flip: the frame is left in the back
    /// buffer, to be looked at or drawn again before it is shown.
    pub fn render_unshown(&mut self, display: &mut Display, list: &DrawList) -> Result<(), GpuError> {
        self.draw_frame(display, list)?;
        display.hold_gpu_frame();
        Ok(())
    }

    fn draw_frame(&mut self, display: &mut Display, list: &DrawList) -> Result<(), GpuError> {
        // At most: a quad holds one triangle or two.
        let triangles_of = |commands: &[DrawCommand]| -> usize { commands.iter().map(|command| list.command_triangles(command).len()).sum() };
        // Each surface takes a clear rect and resolve corners from the arena.
        let surface_vertices = CLEAR_VERTICES + RESOLVE_ARENA_VERTICES;
        // The frame is drawn in as many bands as it takes, its vertices
        // stored once between them.
        let (width, height) = {
            let size = display.size();
            (size.width, size.height)
        };
        let samples = self.samples;
        let band_height = samples.band_height(width, TILE_EDGE);
        let bands = height.div_ceil(band_height) as usize;
        let mut triangles = triangles_of(list.commands());
        let mut surfaces = bands;
        for pass in list.target_passes() {
            if let Some(target) = self.textures.get(pass.target()).and_then(Texture::target_layout) {
                triangles += target.bands() as usize * triangles_of(list.pass_commands(pass));
                surfaces += target.bands() as usize;
            }
        }
        let pose_words: usize = list.poses().iter().map(pose_dwords).sum();
        let fits = |corners: usize| {
            let needed = triangles * corners + surfaces * surface_vertices;
            (needed * shader::VERTEX_DWORDS as usize + pose_words) * 4 <= ARENA_BYTES as usize
        };
        // A quad holds one triangle or two, so at worst it takes four vertices
        // for each. A frame that only fits as triangles goes as triangles.
        let quads = self.quads.filter(|_| fits(4));
        if quads.is_none() && !fits(3) {
            return Err(GpuError::TooManyTriangles { triangles: triangles + surfaces * surface_vertices / 3 });
        }

        let epoch = display.claim_shaders(self.owner);
        let (back, ring) = display.begin_gpu_frame();
        // The previous flip has taken effect, so every submitted frame has
        // finished: retired textures and the arena of two frames ago are free.
        let submitted = self.frame;
        self.retired.retain(|(retired_at, _)| *retired_at > submitted);
        self.retired_skins.retain(|(retired_at, _)| *retired_at > submitted);
        let arena = &mut self.arenas[self.frame % 2];
        self.frame += 1;
        let arena_address = arena.physical().0;
        // Poses go at the far end, so that the vertices keep their indices.
        let words = arena.words();
        let poses_at = words.len() - pose_words;
        let (words, mut pose_space) = words.split_at_mut(poses_at);
        let mut pose_address = arena_address + poses_at as u32 * 4;
        let mut poses = Vec::with_capacity(list.poses().len());
        for pose in list.poses() {
            let length = pose_dwords(pose);
            let (block, rest) = pose_space.split_at_mut(length);
            write_pose(block, pose);
            poses.push(PoseBlock { address: pose_address, dwords: length as u32 });
            pose_address += length as u32 * 4;
            pose_space = rest;
        }
        let mut vertices = Arena { words, written: 0 };

        let commands = &mut Commands { ring };
        let frame = Surface { width: back.size.width, height: back.size.height, depth: false, samples: Samples::One };
        surface_state(commands, frame);
        // This arena held the frame before last, which the vertex cache may
        // still hold some of.
        fetch_cache_flush(commands, arena_address, ARENA_BYTES);
        if self.textures_changed {
            coherency_flush(commands);
            self.textures_changed = false;
        }
        let pixel_loaded = match self.loaded {
            Some(loaded) if loaded.epoch == epoch => loaded.pixel,
            _ => {
                commands.shader(ShaderKind::Vertex, &self.vertex_program);
                None
            }
        };
        let mut programs = Programs {
            loaded: pixel_loaded,
            color: &self.color_program,
            textured: &self.textured_programs,
            radial: &self.radial_programs,
            shadow: &self.shadow_programs,
            vertex: &self.vertex_program,
            resolve: &self.resolve_program,
            skin: &self.skin_program,
        };
        commands.registers(register::PROGRAM_CONTROL, &value::PROGRAM_CONTROL_DRAW);
        let mut pass = PassContext {
            commands,
            programs: &mut programs,
            textures: &mut self.textures,
            skins: &self.skins,
            poses: &poses,
            vertices: &mut vertices,
            arena: arena_address,
            list,
            quads,
        };

        let mut drew_target = false;
        for target_pass in list.target_passes() {
            let id = target_pass.target();
            let Some(target) = pass.textures.get(id).and_then(Texture::target_layout) else {
                continue;
            };

            let band_height = target.band_height();
            let mut top = 0;
            while top < target.height {
                let surface = Surface { width: target.width, height: band_height.min(target.height - top), depth: target.scene, samples: Samples::One };
                pass.begin_surface(surface);
                pass.clear(surface, Rgba8::TRANSPARENT, 0);
                // A scene holds premultiplied color, as the frame does.
                let destination = if target.scene { Destination::Frame } else { Destination::Target };
                pass.draw_commands(list.pass_commands(target_pass), Some(id), destination, top, surface, Window::of(surface, 0), &mut []);
                let destination = ResolveDestination {
                    address: target.address + top / TILE_EDGE * target.pitch_tiles * TILE_BYTES,
                    pitch: target.pitch_tiles * TILE_EDGE,
                    height: surface.height,
                };
                pass.resolve(surface, destination);
                top += surface.height;
            }

            // Later passes and the frame sample what the resolves wrote.
            pass.commands.ring.wait_for_pipeline();
            coherency_flush(pass.commands);
            drew_target = true;
        }

        let color = list.clear_color().unwrap_or(Rgba8::TRANSPARENT);
        // Where each command's vertices are, once the first band has put them
        // there.
        let mut placed = alloc::vec![None; list.commands().len()];
        let mut top = 0;
        while top < frame.height {
            let surface = Surface { height: band_height.min(frame.height - top), samples, ..frame };
            // A resolve leaves copy state behind.
            if drew_target || top > 0 || samples.multisampled() {
                pass.begin_surface(surface);
            }
            // Draws are placed as on the whole frame and moved up into the
            // band.
            pass.commands.registers(register::WINDOW_OFFSET, &[window_offset(top)]);
            pass.clear(surface, color, top);
            pass.draw_commands(list.commands(), None, Destination::Frame, 0, surface, Window::of(surface, top), &mut placed);
            let destination = ResolveDestination { address: back.address.0 + top * back.pitch * TEXEL_BYTES, pitch: back.pitch, height: surface.height };
            pass.resolve(surface, destination);
            top += surface.height;
            // The next band is drawn over this one in EDRAM.
            if top < frame.height {
                pass.commands.ring.wait_for_pipeline();
            }
        }
        // What draws after the frame, the system's own screens among it, is
        // not expecting more than one sample.
        if samples.multisampled() {
            single_sample(pass.commands, frame.width);
        }
        pass.commands.registers(register::VERTEX_CONTROL, &[value::PIXEL_CENTERS_AT_WHOLE]);

        self.loaded = Some(LoadedPrograms { epoch, pixel: programs.loaded });
        Ok(())
    }
}

/// A rectangle of EDRAM from its base, drawn and resolved at once.
#[derive(Clone, Copy)]
struct Surface {
    width: u32,
    height: u32,
    /// Has a depth buffer behind its color.
    depth: bool,
    samples: Samples,
}

/// The rows of the picture a surface holds, from `top` to `bottom`, in which
/// draws and their scissors are placed.
#[derive(Clone, Copy)]
struct Window {
    top: u32,
    bottom: u32,
    width: u32,
}

impl Window {
    fn of(surface: Surface, top: u32) -> Self {
        Self { top, bottom: top + surface.height, width: surface.width }
    }

    /// The window scissor's corners for a draw clipped to `clip`, or `None`
    /// where none of it falls in these rows.
    fn scissor(self, clip: Option<ClipRect>) -> Option<(u32, u32)> {
        let clamp = |value: i32| value.clamp(0, SCISSOR_MAX) as u32;
        let (left, top, right, bottom) = match clip {
            Some(clip) => (clamp(clip.left), clamp(clip.top).max(self.top), clamp(clip.right), clamp(clip.bottom).min(self.bottom)),
            None => (0, self.top, self.width, self.bottom),
        };
        (top < bottom).then_some((top << 16 | left, bottom << 16 | right))
    }
}

/// The window offset register for a surface holding the rows from `top`: a
/// signed 15 bit offset down in bits 16-30.
const fn window_offset(top: u32) -> u32 {
    ((top as i32).wrapping_neg() as u32 & 0x7fff) << 16
}

impl Surface {
    /// EDRAM tiles of the color buffer, which the depth buffer follows.
    fn color_tiles(self) -> u32 {
        self.samples.tiles(self.width, self.height)
    }

    fn edram_tiles(self) -> u32 {
        self.color_tiles() * if self.depth { 2 } else { 1 }
    }

    /// Depth info register (0x2002): the base in tiles in bits 0-11, format
    /// 24:8 fixed point (0) in bit 16.
    fn depth_info(self) -> u32 {
        if self.depth { self.color_tiles() } else { 0 }
    }

    /// Bottom right corner (exclusive) as the scissor registers take it.
    fn corner(self) -> u32 {
        self.height << 16 | self.width
    }
}

/// Where a resolve writes: tiled texels, `pitch` per row.
#[derive(Clone, Copy)]
struct ResolveDestination {
    address: u32,
    pitch: u32,
    height: u32,
}

/// The memory of a render target texture in whole tiles. Its surfaces and
/// resolves cover whole tiles: on the development kit a 4x2 surface and
/// resolve stopped the GPU, a 128x64 one drew correctly. The texels past
/// the texture size are never sampled.
#[derive(Clone, Copy)]
struct TargetLayout {
    width: u32,
    height: u32,
    pitch_tiles: u32,
    address: u32,
    scene: bool,
}

impl TargetLayout {
    /// Rows of one EDRAM surface: the most whole tile rows whose EDRAM
    /// tiles fit the EDRAM. A taller target is drawn in bands.
    fn band_height(self) -> u32 {
        // Checked to fit when it was made.
        if self.scene {
            return self.height;
        }
        Samples::One.band_height(self.width, TILE_EDGE)
    }

    fn bands(self) -> u32 {
        self.height.div_ceil(self.band_height())
    }
}

/// What the draws of one frame share.
struct PassContext<'a, 'r, 'p> {
    commands: &'a mut Commands<'r>,
    programs: &'a mut Programs<'p>,
    textures: &'a mut TextureSlots<Texture>,
    skins: &'a TextureSlots<SkinMesh>,
    poses: &'a [PoseBlock],
    vertices: &'a mut Arena<'a>,
    arena: u32,
    list: &'a DrawList,
    quads: Option<QuadSplit>,
}

impl PassContext<'_, '_, '_> {
    /// Window, surface, viewport, render state and program control for
    /// drawing into `surface`.
    fn begin_surface(&mut self, surface: Surface) {
        surface_state(self.commands, surface);
        self.commands.registers(register::PROGRAM_CONTROL, &value::PROGRAM_CONTROL_DRAW);
    }

    /// Fills `surface`, which holds the rows from `top`, with `color`,
    /// ignoring blending and the mask.
    fn clear(&mut self, surface: Surface, color: Rgba8, top: u32) {
        let window = Window::of(surface, top);
        let (width, top, bottom) = (surface.width as f32, window.top as f32, window.bottom as f32);
        let first = self.vertices.vertex_count();
        let corner = |x: f32, y: f32| Vertex { position: [x, y], uv: [0.0, 0.0], color };
        for vertex in [corner(0.0, top), corner(width, top), corner(width, bottom), corner(0.0, top), corner(width, bottom), corner(0.0, bottom)] {
            // As far away as depth goes.
            self.vertices.push(&vertex, 1.0);
        }
        let depth = if surface.depth { value::DEPTH_CONTROL_CLEAR } else { value::DEPTH_CONTROL_2D };
        let vertices = VertexSource::Arena { address: self.arena, first };
        draw(self.commands, self.programs, PixelProgram::Color, vertices, Primitive::TriangleList, CLEAR_VERTICES, BLEND_REPLACE, ColorWriteMask::ALL, depth, None, window);
    }

    /// Draws `draw_commands` moved up by `top` rows, clipped to `window`. A
    /// command sampling `skip`, the pass's own target, draws nothing.
    /// `placed` keeps where each command's vertices went, for drawing the
    /// same list again; it may be empty.
    #[allow(clippy::too_many_arguments)]
    fn draw_commands(
        &mut self,
        draw_commands: &[DrawCommand],
        skip: Option<TextureId>,
        destination: Destination,
        top: u32,
        surface: Surface,
        window: Window,
        placed: &mut [Option<(usize, usize)>],
    ) {
        let source = self.list.vertices();
        let depths = self.list.depths();
        let shift = top as f32;
        // Whether the skin program is in place of the vertex program.
        let mut skinning = false;
        for (ordinal, command) in draw_commands.iter().enumerate() {
            let depth = match command.depth() {
                None => value::DEPTH_CONTROL_2D,
                // Meshes are drawn into scene targets only.
                Some(_) if !surface.depth => continue,
                Some(Depth::Write) => value::DEPTH_CONTROL_WRITE,
                Some(Depth::Test) => value::DEPTH_CONTROL_TEST,
            };
            // Radial mapping measures from the center of the texture
            // coordinates, which the program expects at the origin.
            let center = match command.sampler().mapping {
                TextureMapping::Direct => [0.0, 0.0],
                TextureMapping::Radial => [RADIAL_CENTER, RADIAL_CENTER],
            };
            let mode = command.blend();
            let pixel = match command.texture() {
                None => PixelProgram::Color,
                Some(id) if Some(id) == skip => continue,
                Some(id) => {
                    let Some(texture) = self.textures.get_mut(id) else {
                        continue;
                    };
                    let (width, height) = (texture.width, texture.height);
                    let shadow = command.shadow();
                    let source = match shadow {
                        Some(_) => texture.alpha_source(),
                        None => {
                            let Ok(source) = texture.source(mode) else {
                                continue;
                            };
                            source
                        }
                    };
                    let constant = texture_fetch_constant(source, width, height, command.sampler());
                    self.commands.registers(register::FETCH_CONSTANTS, &constant);
                    match shadow {
                        // The program reads only alpha.
                        Some(shadow) => {
                            let color = shadow.color;
                            let channel = |value: u8| float(f32::from(value) / 255.0);
                            self.commands.registers(register::PIXEL_CONSTANTS, &[
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                channel(color.red()),
                                channel(color.green()),
                                channel(color.blue()),
                                channel(color.alpha()),
                                float(1.0 / width as f32),
                                float(1.0 / height as f32),
                                float(shader::SHADOW_ALPHA_EPSILON),
                                float(1.0),
                            ]);
                            let output = if mode.uses_straight_source() {
                                ShadowOutput::Straight
                            } else {
                                ShadowOutput::Premultiplied
                            };
                            PixelProgram::Shadow(output)
                        }
                        None => PixelProgram::Texture { mapping: command.sampler().mapping, conversion: source.conversion },
                    }
                }
            };

            let primitive = if self.quads.is_some() && command.skin().is_none() { Primitive::QuadList } else { Primitive::TriangleList };
            let (vertices, count) = match command.skin() {
                Some(skin) => {
                    let (Some(mesh), Some(&pose)) = (self.skins.get(skin.skin.0), self.poses.get(skin.pose as usize)) else {
                        continue;
                    };
                    if skin.first + skin.count > mesh.vertices {
                        continue;
                    }
                    let address = mesh.buffer.physical().0;
                    if !skinning {
                        self.commands.shader(ShaderKind::Vertex, self.programs.skin);
                        self.commands.registers(register::PROGRAM_CONTROL, &value::PROGRAM_CONTROL_SKIN);
                        // The memory may have held something else.
                        fetch_cache_flush(self.commands, address, mesh.dwords() * 4);
                        skinning = true;
                    }
                    let first = SKIN_PAD + skin.first;
                    (VertexSource::Skin { address, dwords: mesh.dwords(), first, pose }, skin.count as usize)
                }
                None => {
                    if skinning {
                        self.end_skinning();
                        skinning = false;
                    }
                    let (first, count) = placed.get(ordinal).copied().flatten().unwrap_or_else(|| {
                        let first = self.vertices.vertex_count();
                        let arena = &mut *self.vertices;
                        let mut push = |index: u32| {
                            let vertex = source[index as usize];
                            let moved = Vertex {
                                position: [vertex.position[0], vertex.position[1] - shift],
                                uv: [vertex.uv[0] - center[0], vertex.uv[1] - center[1]],
                                ..vertex
                            };
                            arena.push(&moved, depths[index as usize]);
                        };
                        let triangles = self.list.command_triangles(command);
                        match self.quads {
                            Some(split) => quads(triangles, |mut quad| {
                                // Turned by one, the other diagonal is the
                                // one the triangles share.
                                if split == QuadSplit::SecondFourth {
                                    quad.rotate_left(1);
                                }
                                quad.into_iter().for_each(&mut push);
                            }),
                            None => triangles.iter().flatten().copied().for_each(push),
                        }
                        let count = self.vertices.vertex_count() - first;
                        if let Some(slot) = placed.get_mut(ordinal) {
                            *slot = Some((first, count));
                        }
                        (first, count)
                    });
                    (VertexSource::Arena { address: self.arena, first }, count)
                }
            };
            let clip = command.clip().map(|clip| ClipRect { top: clip.top - top as i32, bottom: clip.bottom - top as i32, ..clip });
            draw(self.commands, self.programs, pixel, vertices, primitive, count, blend(mode, destination), command.color_write(), depth, clip, window);
        }
        if skinning {
            self.end_skinning();
        }
    }

    /// Puts the vertex program for flat and mesh draws back.
    fn end_skinning(&mut self) {
        self.commands.shader(ShaderKind::Vertex, self.programs.vertex);
        self.commands.registers(register::PROGRAM_CONTROL, &value::PROGRAM_CONTROL_DRAW);
    }

    /// Copies `surface` to `destination`.
    fn resolve(&mut self, surface: Surface, destination: ResolveDestination) {
        let (width, height) = (surface.width as f32, surface.height as f32);
        let corners = [[0.0, 0.0], [width, 0.0], [0.0, height]];
        let packed = self.arena + self.vertices.push_packed_corners(corners);
        resolve(self.commands, surface, destination, packed, self.programs);
    }
}

/// Window, surface, viewport and render state for drawing into `surface`.
fn surface_state(commands: &mut Commands, surface: Surface) {
    commands.registers(register::SCREEN_SCISSOR, &value::SCREEN_SCISSOR);
    commands.registers(register::WINDOW_OFFSET, &[0, 0, surface.corner()]);
    commands.registers(register::MISC_05C8, &[value::MISC_05C8]);
    commands.registers(register::MISC_0F01, &[value::MISC_0F01]);
    commands.registers(register::SURFACE, &[surface_info(surface.width, surface.samples), 0, surface.depth_info()]);
    commands.registers(register::AA_CONFIG, &[surface.samples.aa_config()]);
    commands.registers(register::VERTEX_CONTROL, &[value::PIXEL_CENTERS_AT_HALF]);
    // Every sample is drawn to, whatever was left there.
    commands.registers(register::AA_MASK, &[value::AA_MASK]);
    commands.registers(register::MISC_2100, &[value::MISC_2100_DRAW, 0, 0]);
    commands.registers(register::COLOR_MASK, &[u32::from(ColorWriteMask::ALL.bits())]);
    commands.registers(register::STENCIL_210D, &[value::STENCIL_210D, value::ALPHA_REFERENCE]);
    let (width, height) = (surface.width as f32, surface.height as f32);
    commands.registers(register::VIEWPORT, &[float(width / 2.0), float(width / 2.0), float(-height / 2.0), float(height / 2.0), float(1.0), float(0.0)]);
    let normal = blend(BlendMode::Normal, Destination::Frame);
    commands.registers(register::DEPTH_CONTROL, &[
        value::DEPTH_CONTROL_2D,
        normal,
        value::COLOR_CONTROL,
        0,
        value::CLIP_CONTROL,
        setup_control(surface.samples),
        value::VIEWPORT_TRANSFORM_PIXELS,
    ]);
    commands.registers(register::MODE_CONTROL, &[Mode::Draw as u32]);
    commands.registers(register::BLEND_CONTROL_1, &[normal, normal, normal]);
    commands.packet(opcode::STATE_3B, &[value::STATE_3B_FRAME]);
}

/// Turns multisampling off, leaving the surface's size as it is.
fn single_sample(commands: &mut Commands, width: u32) {
    commands.registers(register::SURFACE, &[surface_info(width, Samples::One), 0]);
    commands.registers(register::AA_CONFIG, &[Samples::One.aa_config()]);
    commands.registers(register::CLIP_CONTROL, &[value::CLIP_CONTROL, value::SETUP_CONTROL, value::VIEWPORT_TRANSFORM_PIXELS]);
}

/// Make the next fetches from `size` bytes at `address` read memory.
fn fetch_cache_flush(commands: &mut Commands, address: u32, size: u32) {
    commands.registers(register::COHERENCY_STATUS, &[value::COHERENCY_FETCH_CACHES]);
    commands.registers(register::COHERENCY_SIZE, &[size, address]);
    commands.packet(opcode::WAIT, &[WAIT_REGISTER_EQUAL, u32::from(register::COHERENCY_STATUS), 0, value::COHERENCY_BUSY, value::WAIT_INTERVAL]);
}

/// Make the GPU's caches coherent with memory the CPU wrote, then wait for
/// the flush, as D3D does before sampling new data.
fn coherency_flush(commands: &mut Commands) {
    commands.registers(register::COHERENCY_STATUS, &[value::COHERENCY_START]);
    commands.registers(register::COHERENCY_SIZE, &value::COHERENCY_RANGE);
    commands.packet(opcode::WAIT, &[WAIT_REGISTER_EQUAL, u32::from(register::COHERENCY_STATUS), 0, value::COHERENCY_BUSY, value::WAIT_INTERVAL]);
}

/// The pixel programs and the one the GPU holds.
struct Programs<'p> {
    loaded: Option<PixelProgram>,
    vertex: &'p [u32],
    resolve: &'p [u32],
    skin: &'p [u32],
    color: &'p [u32],
    textured: &'p ConversionPrograms,
    radial: &'p ConversionPrograms,
    shadow: &'p ShadowPrograms,
}

impl Programs<'_> {
    fn select(&mut self, commands: &mut Commands, pixel: PixelProgram) {
        if self.loaded == Some(pixel) {
            return;
        }
        let program = match pixel {
            PixelProgram::Color => self.color,
            PixelProgram::Texture { mapping: TextureMapping::Direct, conversion } => self.textured.program(conversion),
            PixelProgram::Texture { mapping: TextureMapping::Radial, conversion } => self.radial.program(conversion),
            PixelProgram::Shadow(ShadowOutput::Premultiplied) => &self.shadow.premultiplied,
            PixelProgram::Shadow(ShadowOutput::Straight) => &self.shadow.straight,
        };
        commands.shader(ShaderKind::Pixel, program);
        self.loaded = Some(pixel);
    }
}

/// Writes the vertex fetch constants and the index offset that make the
/// source's vertices the draw's vertices 0... All draws of a frame fetch from
/// the arena base and are told apart by the index offset: the GPU reuses
/// transformed vertices by index, so draws whose fetch constant moves the
/// base while their indices restart at 0 drew the vertices of an earlier
/// draw.
fn vertex_source(commands: &mut Commands, source: VertexSource, count: usize) {
    let constant = shader::VERTEX_FETCH_CONSTANT;
    // Three vertex fetch constants share a slot of six dwords; unused ones
    // hold the value D3D leaves there.
    let slot = register::FETCH_CONSTANTS + (constant / 3 * 6) as u16;
    let [unused0, unused1] = value::UNUSED_VERTEX_FETCH;
    let (first, values) = match source {
        VertexSource::Arena { address, first } => {
            let dwords = (first + count) as u32 * shader::VERTEX_DWORDS;
            (first as u32, [unused0, unused1, unused0, unused1, address | fetch::TYPE_VERTEX, vertex_fetch_size(dwords)])
        }
        VertexSource::Skin { address, dwords, first, pose } => {
            // The pose's constant is the second of the slot.
            const _: () = assert!(shader::POSE_FETCH_CONSTANT / 3 == shader::VERTEX_FETCH_CONSTANT / 3 && shader::POSE_FETCH_CONSTANT % 3 == 1);
            let pose_fetch = [pose.address | fetch::TYPE_VERTEX, vertex_fetch_size(pose.dwords)];
            (first, [unused0, unused1, pose_fetch[0], pose_fetch[1], address | fetch::TYPE_VERTEX, vertex_fetch_size(dwords)])
        }
    };
    commands.registers(slot, &values);
    commands.registers(register::CONSTANTS_5000, &value::CONSTANTS_5000_DRAW);
    commands.registers(register::INDEX_OFFSET, &[first]);
}

#[allow(clippy::too_many_arguments)]
fn draw(
    commands: &mut Commands,
    programs: &mut Programs,
    pixel: PixelProgram,
    vertices: VertexSource,
    primitive: Primitive,
    count: usize,
    blend_value: u32,
    color_write: ColorWriteMask,
    depth_control: u32,
    clip: Option<ClipRect>,
    window: Window,
) {
    let Some((top_left, bottom_right)) = window.scissor(clip).filter(|_| count > 0) else {
        return;
    };
    programs.select(commands, pixel);
    commands.registers(register::DEPTH_CONTROL, &[depth_control]);
    commands.registers(register::BLEND_CONTROL, &[blend_value]);
    // D3D's COLORWRITEENABLE setter (0x92125008) stores the state's bits
    // unchanged as bits 0-3 of this register.
    commands.registers(register::COLOR_MASK, &[u32::from(color_write.bits())]);
    // Window scissor: top left and bottom right (exclusive), y << 16 | x,
    // moved with the window offset as the vertices are.
    commands.registers(register::WINDOW_SCISSOR, &[top_left, bottom_right]);
    vertex_source(commands, vertices, count);
    commands.packet(opcode::DRAW, &[0, draw_control(count as u32, primitive)]);
}

/// Copy `surface` to `destination` (D3D's resolve, 0x92134FF0, writes the
/// destination's texel pitch and its height in rows into 0x231A). The rect
/// list of the copy is the three corners at `packed`, run through a program
/// of its own, as Direct3D, libxenon and xsdk all do: with the drawing
/// program left in place, a retail console skipped two resolves in three.
/// The drawing program is loaded again afterwards.
fn resolve(commands: &mut Commands, surface: Surface, destination: ResolveDestination, packed: u32, programs: &Programs) {
    // The copy is of the surface itself, wherever its rows are on the frame.
    commands.registers(register::WINDOW_OFFSET, &[0, 0, surface.corner()]);
    fetch_cache_flush(commands, packed & !(PAGE_BYTES - 1), 2 * PAGE_BYTES);
    commands.registers(register::SURFACE, &[surface_info(surface.width, surface.samples), 0]);
    commands.registers(register::AA_CONFIG, &[surface.samples.aa_config()]);
    commands.registers(register::COLOR_MASK, &[u32::from(ColorWriteMask::ALL.bits())]);
    commands.registers(register::RESOLVE, &[value::RESOLVE_CONTROL | surface.samples.resolve_select(), destination.address, destination.height << 16 | destination.pitch, value::RESOLVE_DESTINATION_FORMAT]);
    // Written twice, as xsdk does.
    commands.registers(register::MODE_CONTROL, &[Mode::Copy as u32]);
    commands.registers(register::MODE_CONTROL, &[Mode::Copy as u32]);
    commands.registers(register::DEPTH_CONTROL, &[0]);
    commands.registers(register::MISC_05C8, &[value::MISC_05C8]);
    commands.packet(opcode::STATE_3B, &[value::STATE_3B_RESOLVE]);
    commands.shader(ShaderKind::Vertex, programs.resolve);
    commands.registers(register::PROGRAM_CONTROL, &value::PROGRAM_CONTROL_RESOLVE);
    commands.registers(register::DEPTH_2203, &[0]);
    commands.registers(register::MISC_2100, &[value::MISC_2100_RESOLVE, 0, 0]);
    commands.registers(register::CLIP_CONTROL, &[value::CLIP_CONTROL, setup_control(surface.samples), value::VIEWPORT_TRANSFORM_PIXELS]);
    commands.registers(register::COPY_2007, &[0]);
    commands.registers(register::AA_MASK, &[value::AA_MASK]);
    let [unused0, unused1] = value::UNUSED_VERTEX_FETCH;
    let corners = [packed | fetch::TYPE_VERTEX, vertex_fetch_size(RESOLVE_CORNERS * PACKED_CORNER_DWORDS)];
    commands.registers(register::FETCH_CONSTANTS, &[corners[0], corners[1], unused0, unused1, unused0, unused1]);
    commands.registers(register::CONSTANTS_5000, &[0; 3]);
    commands.packet(opcode::DRAW_SHORT, &[draw_control(RESOLVE_CORNERS, Primitive::RectList)]);
    commands.packet(opcode::RESOLVE_EVENT, &[value::RESOLVE_EVENT]);
    // Wait for the copy to reach memory.
    let start = destination.address & !(PAGE_BYTES - 1);
    let rows = destination.height.next_multiple_of(TILE_EDGE);
    let end = (destination.address + destination.pitch * rows * 4).next_multiple_of(PAGE_BYTES);
    commands.registers(register::COHERENCY_STATUS, &[value::COHERENCY_RESOLVE]);
    commands.registers(register::COHERENCY_SIZE, &[end - start, start]);
    commands.packet(opcode::WAIT, &[WAIT_REGISTER_EQUAL, u32::from(register::COHERENCY_STATUS), 0, value::COHERENCY_BUSY, value::WAIT_INTERVAL]);
    commands.registers(register::RESOLVE, &[0]);
    commands.registers(register::RESOLVE_INFO, &[0]);
    commands.registers(register::MISC_05C8, &[value::MISC_05C8]);
    commands.packet(opcode::STATE_3B, &[value::STATE_3B_RESOLVE]);
    commands.shader(ShaderKind::Vertex, programs.vertex);
    commands.registers(register::FLUSH_0E00, &[FLUSH]);
    commands.registers(register::FLUSH_0E40, &[FLUSH]);
    commands.packet(opcode::STATE_3B, &[value::STATE_3B_END]);
}

impl TextureStore for Textures {
    fn create_texture(&mut self, image: Image) -> Result<TextureId, TextureError> {
        self.add(Texture::new(image)?)
    }

    fn create_dxt1_texture(&mut self, picture: Dxt1) -> Result<TextureId, TextureError> {
        self.add(Texture::compressed(&picture)?)
    }

    fn update_texture(&mut self, id: TextureId, image: Image) -> Result<(), TextureError> {
        let target = *self.textures.get(id).ok_or(TextureError::UnknownTexture { id })?;
        if target {
            return Err(TextureError::RenderTarget { id });
        }

        self.changes.0.push(Change::Texture(id, Texture::new(image)?));
        Ok(())
    }

    fn create_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError> {
        self.add(Texture::target(width, height, false)?)
    }

    fn create_scene_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError> {
        self.add(Texture::target(width, height, true)?)
    }

    fn destroy_texture(&mut self, id: TextureId) -> Result<(), TextureError> {
        self.textures.remove(id).ok_or(TextureError::UnknownTexture { id })?;
        self.changes.0.push(Change::NoTexture(id));
        Ok(())
    }

    fn create_skin(&mut self, vertices: &[SkinVertex]) -> Result<SkinId, TextureError> {
        let mesh = SkinMesh::new(vertices)?;
        let id = self.skins.insert(())?;
        self.changes.0.push(Change::Skin(id, mesh));
        Ok(SkinId(id))
    }

    fn destroy_skin(&mut self, id: SkinId) -> Result<(), TextureError> {
        self.skins.remove(id.0).ok_or(TextureError::UnknownTexture { id: id.0 })?;
        self.changes.0.push(Change::NoSkin(id.0));
        Ok(())
    }
}

impl TextureStore for Gpu {
    fn create_texture(&mut self, image: Image) -> Result<TextureId, TextureError> {
        self.textures.create_texture(image)
    }

    fn create_dxt1_texture(&mut self, picture: Dxt1) -> Result<TextureId, TextureError> {
        self.textures.create_dxt1_texture(picture)
    }

    fn update_texture(&mut self, id: TextureId, image: Image) -> Result<(), TextureError> {
        self.textures.update_texture(id, image)
    }

    fn create_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError> {
        self.textures.create_target(width, height)
    }

    fn create_scene_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError> {
        self.textures.create_scene_target(width, height)
    }

    fn destroy_texture(&mut self, id: TextureId) -> Result<(), TextureError> {
        self.textures.destroy_texture(id)
    }

    fn create_skin(&mut self, vertices: &[SkinVertex]) -> Result<SkinId, TextureError> {
        self.textures.create_skin(vertices)
    }

    fn destroy_skin(&mut self, id: SkinId) -> Result<(), TextureError> {
        self.textures.destroy_skin(id)
    }
}
