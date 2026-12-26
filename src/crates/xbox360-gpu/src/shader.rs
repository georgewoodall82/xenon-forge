//! Encoder for the subset of the Xenos shader microcode that the renderer
//! uses, and the renderer's programs. The encoding was derived from
//! observed programs and checked on hardware (docs: xenos-gpu.md in
//! openblades' docs/re-notes). Every program here is generated; no
//! microcode is copied.
//!
//! A program is control flow followed by fetch and ALU instructions of three
//! dwords each, addressed in three-dword units from the program start.

use alloc::vec::Vec;

/// Opcodes of control flow instructions (bits 44-47).
#[derive(Clone, Copy)]
#[repr(u64)]
enum ControlOpcode {
    Exec = 1,
    ExecEnd = 2,
    Allocate = 0xc,
}

/// Bit 41 of every observed exec instruction.
const EXEC_FLAG: u64 = 0x200;
/// Allocation kinds in bits 40-43 of an allocate instruction.
const ALLOCATE_POSITION: u64 = 0x200;
const ALLOCATE_PARAMETERS: u64 = 0x400;
const CONTROL_OPCODE_SHIFT: u64 = 12;
/// The high 16 bits of an instruction start at bit 32.
const CONTROL_HIGH_SHIFT: u64 = 32;
const LOW_HALF: u32 = 0xffff;

/// Control flow instruction (48 bits; two pack into three dwords).
pub enum ControlFlow {
    /// Runs `count` instructions from `address`. Bit i of `fetches` marks
    /// instruction i as a fetch, bit i of `vertex_fetches` as a vertex
    /// fetch. `end` ends the program after it. `synced` holds its first
    /// instruction until the fetches of the clauses before have arrived.
    Exec { address: u32, count: u32, fetches: u32, vertex_fetches: u32, synced: bool, end: bool },
    /// Allocates the position export of a vertex shader.
    AllocatePosition,
    /// Allocates interpolator exports (vertex shader) or color exports
    /// (pixel shader).
    AllocateParameters,
    Nop,
}

impl ControlFlow {
    fn bits(&self) -> u64 {
        match *self {
            Self::Exec { address, count, fetches, vertex_fetches, synced, end } => {
                // Two bits an instruction: a fetch, and serialize.
                let mut sequence = if synced { 0b10u32 } else { 0 };
                for i in 0..count {
                    if fetches & (1 << i) != 0 {
                        sequence |= 1 << (2 * i);
                    }
                }
                let low = address | (count << 12) | (sequence << 16) | (vertex_fetches << 28);
                let opcode = if end { ControlOpcode::ExecEnd } else { ControlOpcode::Exec };
                u64::from(low) | (((opcode as u64) << CONTROL_OPCODE_SHIFT | EXEC_FLAG) << CONTROL_HIGH_SHIFT)
            }
            Self::AllocatePosition => ((ControlOpcode::Allocate as u64) << CONTROL_OPCODE_SHIFT | ALLOCATE_POSITION) << CONTROL_HIGH_SHIFT,
            Self::AllocateParameters => ((ControlOpcode::Allocate as u64) << CONTROL_OPCODE_SHIFT | ALLOCATE_PARAMETERS) << CONTROL_HIGH_SHIFT,
            Self::Nop => 0,
        }
    }
}

/// Packs control flow pairs: instruction A is dword 0 and the low half of
/// dword 1, instruction B the high half of dword 1 and dword 2.
fn control_flow(program: &mut Vec<u32>, instructions: &[ControlFlow]) {
    for pair in instructions.chunks(2) {
        let a = pair[0].bits();
        let b = pair.get(1).map_or(0, ControlFlow::bits);
        program.push(a as u32);
        program.push(((a >> 32) as u32 & LOW_HALF) | ((b as u32 & LOW_HALF) << 16));
        program.push((b >> 16) as u32);
    }
}

/// Destination swizzle of a fetch, 3 bits per component.
const fn swizzle(x: u32, y: u32, z: u32, w: u32) -> u32 {
    x | y << 3 | z << 6 | w << 9
}

const SELECT_ZERO: u32 = 4;
const SELECT_ONE: u32 = 5;
const SELECT_NONE: u32 = 7;

/// Data formats of vertex fetches.
const FORMAT_8_8_8_8: u32 = 0x06;
const FORMAT_32_32_FLOAT: u32 = 0x25;
const FORMAT_32_32_32_FLOAT: u32 = 0x39;
const FORMAT_32_32_32_32_FLOAT: u32 = 0x26;
/// Number format field: float data, or normalized unsigned bytes.
const NUMBER_FLOAT: u32 = 3;
const NUMBER_NORMALIZED: u32 = 0;
const NUMBER_UNSIGNED_INTEGER: u32 = 2;

struct VertexFetch {
    destination: u32,
    /// The register and component that hold the index, for a full fetch.
    source: (u32, u32),
    /// Dwords to fetch ahead for a full fetch and its mini fetches, less
    /// one, at most 7.
    prefetch: u32,
    constant: u32,
    /// Reuses the address of the previous full fetch.
    mini: bool,
    format: u32,
    number_format: u32,
    swizzle: u32,
    stride: u32,
    offset: u32,
}

impl VertexFetch {
    fn encode(&self) -> [u32; 3] {
        let (register, component) = self.source;
        let ahead = if self.mini { 0 } else { self.prefetch << 27 };
        let word0 = (register << 5) | (self.destination << 12) | FETCH_FLAG_19 | ((self.constant / 3) << 20) | ((self.constant % 3) << 25) | ahead | (component << 30);
        let mini = if self.mini { 1 << 30 } else { 0 };
        let word1 = self.swizzle | (self.number_format << 12) | (self.format << 16) | mini;
        [word0, word1, self.stride | (self.offset << 8)]
    }
}

/// Texture fetch of fetch constant `constant` at the coordinates in
/// register `source` into `destination`, all components.
fn texture_fetch(destination: u32, source: u32, constant: u32) -> [u32; 3] {
    let word0 = FETCH_OPCODE_TEXTURE | (source << 5) | (destination << 12) | FETCH_FLAG_19 | (constant << 20) | TEXTURE_FETCH_FLAG_28;
    [word0, swizzle(0, 1, 2, 3) | TEXTURE_FETCH_FILTER_BITS, TEXTURE_FETCH_WORD2]
}

/// Fetch opcode of a texture fetch (a vertex fetch is 0).
const FETCH_OPCODE_TEXTURE: u32 = 1;
/// Set in every observed fetch.
const FETCH_FLAG_19: u32 = 1 << 19;
/// Set in every observed texture fetch.
const TEXTURE_FETCH_FLAG_28: u32 = 1 << 28;
/// Filter fields of the observed texture fetches (dword 1 above the swizzle).
const TEXTURE_FETCH_FILTER_BITS: u32 = 0x1f1f_f000;
/// Dword 2 of the observed texture fetches.
const TEXTURE_FETCH_WORD2: u32 = 0x4000;

/// Top byte of every observed ALU instruction (scalar half unused).
const ALU_WORD0_BASE: u32 = 0xc800_0000;
/// Bit 15 of dword 0: the destination is an export.
const ALU_EXPORT: u32 = 1 << 15;
/// Bits 8-13 of dword 0: the register the scalar half writes.
const SCALAR_DESTINATION_SHIFT: u32 = 8;
/// Bits 29-31 of dword 2: the three operands are registers.
const ALU_SOURCES_REGISTERS: u32 = 0xe000_0000;

const VECTOR_MUL: u32 = 1;
const VECTOR_MAX: u32 = 2;
const EXPORT_POSITION: u32 = 62;
const MASK_ALL: u32 = 0xf;
const MASK_XY: u32 = 0x3;
/// Source swizzles that replicate y into z and w, for xy-only operands.
const SWIZZLE_XY: u32 = 0x00b0_b000;

/// Vector ALU instruction that exports `operation(a, b)` to `destination`.
/// The maximum of a register with itself is a move.
fn export(destination: u32, mask: u32, operation: u32, a: u32, b: u32, swizzles: u32) -> [u32; 3] {
    [ALU_WORD0_BASE | ALU_EXPORT | (mask << 16) | destination, swizzles, ALU_SOURCES_REGISTERS | (operation << 24) | (a << 16) | (b << 8)]
}

/// Scalar opcode field (dword 0 bits 26-31) of an ALU instruction without a
/// scalar operation, as in [`ALU_WORD0_BASE`].
const SCALAR_NONE: u32 = 50;
// Scalar opcodes. A scalar operation reads operand C through its swizzle
// and writes the components of its mask (dword 0 bits 20-23) of the
// destination, as the dashboard's radial gradient program uses them
// (xenos-gpu.md, Scalar operations).
/// `c.x + c.w` of the swizzled operand.
const SCALAR_ADD: u32 = 0;
/// Square root. The programs give it an operand with x in every component.
const SCALAR_SQRT: u32 = 40;
/// Source swizzle that replicates x into every component.
const SWIZZLE_XXXX: u32 = 0x6c;
/// Source swizzle x, y, y, y: puts y in w for [`SCALAR_ADD`].
const SWIZZLE_XYYY: u32 = 0xb0;
const MASK_X: u32 = 0x1;
const MASK_XYZ: u32 = 0x7;
/// Operand B swizzle (dword 1 bits 8-15) that replicates w into every
/// component.
const SWIZZLE_B_WWWW: u32 = 0x1b << 8;

/// Vector ALU instruction that writes `operation(a, b)` to register
/// `destination` under `mask`, all operands registers.
fn vector(destination: u32, mask: u32, operation: u32, a: u32, b: u32, swizzles: u32) -> [u32; 3] {
    [SCALAR_NONE << 26 | (mask << 16) | destination, swizzles, ALU_SOURCES_REGISTERS | (operation << 24) | (a << 16) | (b << 8)]
}

/// What a textured pixel program does with the fetched texel before it
/// multiplies it by the vertex color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexelConversion {
    Unchanged,
    /// Multiplies the color by the texel's own alpha: straight texels drawn
    /// with a blend mode whose source is premultiplied.
    Premultiply,
}

/// The texel conversion instructions on register 0, ahead of the export.
fn convert_texel(program: &mut Vec<u32>, conversion: TexelConversion) {
    match conversion {
        TexelConversion::Unchanged => {}
        TexelConversion::Premultiply => program.extend(vector(0, MASK_XYZ, VECTOR_MUL, 0, 0, SWIZZLE_B_WWWW)),
    }
}

/// Instructions of [`convert_texel`].
fn conversion_instructions(conversion: TexelConversion) -> u32 {
    match conversion {
        TexelConversion::Unchanged => 0,
        TexelConversion::Premultiply => 1,
    }
}

/// Scalar ALU instruction that writes `operation(c)` of register `source`
/// to the x component of register `destination`. The vector half writes
/// nothing.
fn scalar(destination: u32, operation: u32, source: u32, swizzle: u32) -> [u32; 3] {
    [operation << 26 | MASK_X << 20 | destination << SCALAR_DESTINATION_SHIFT | destination, swizzle, ALU_SOURCES_REGISTERS | (VECTOR_MAX << 24) | (source << 16) | (source << 8) | source]
}

/// Vertex fetch constant the vertex shader reads.
pub const VERTEX_FETCH_CONSTANT: u32 = 95;
/// Dwords per vertex: position x, y, depth, uv u, v, color.
pub const VERTEX_DWORDS: u32 = 6;

/// Vertex shader: position (pixels) and depth to the position export with
/// w = 1, uv to interpolator 0, color (red in the low byte) to interpolator 1.
pub fn vertex_program() -> Vec<u32> {
    let mut program = Vec::new();
    control_flow(&mut program, &[
        ControlFlow::Exec { address: 3, count: 3, fetches: 0b111, vertex_fetches: 0b111, synced: false, end: false },
        ControlFlow::AllocatePosition,
        ControlFlow::Exec { address: 6, count: 1, fetches: 0, vertex_fetches: 0, synced: false, end: false },
        ControlFlow::AllocateParameters,
        ControlFlow::Exec { address: 7, count: 2, fetches: 0, vertex_fetches: 0, synced: false, end: true },
        ControlFlow::Nop,
    ]);
    let fetch = |destination, mini, format, number_format, swizzle, offset| {
        VertexFetch { destination, source: (0, X), prefetch: 4, constant: VERTEX_FETCH_CONSTANT, mini, format, number_format, swizzle, stride: VERTEX_DWORDS, offset }.encode()
    };
    program.extend(fetch(2, false, FORMAT_32_32_32_FLOAT, NUMBER_FLOAT, swizzle(0, 1, 2, SELECT_ONE), 0));
    program.extend(fetch(1, true, FORMAT_32_32_FLOAT, NUMBER_FLOAT, swizzle(0, 1, SELECT_NONE, SELECT_NONE), 3));
    program.extend(fetch(0, true, FORMAT_8_8_8_8, NUMBER_NORMALIZED, swizzle(0, 1, 2, 3), 5));
    program.extend(export(EXPORT_POSITION, MASK_ALL, VECTOR_MAX, 2, 2, 0));
    program.extend(export(0, MASK_XY, VECTOR_MAX, 1, 1, SWIZZLE_XY));
    program.extend(export(1, MASK_ALL, VECTOR_MAX, 0, 0, 0));
    program
}

/// Vertex shader of a resolve's rect list: the position (pixels) in vertex
/// fetch constant 0 to the position export, and nothing else. Parameter
/// space is allocated all the same, as xsdk's resolve program does.
pub fn resolve_vertex_program() -> Vec<u32> {
    let mut program = Vec::new();
    control_flow(&mut program, &[
        ControlFlow::Exec { address: 2, count: 1, fetches: 1, vertex_fetches: 1, synced: false, end: false },
        ControlFlow::AllocateParameters,
        ControlFlow::AllocatePosition,
        ControlFlow::Exec { address: 3, count: 1, fetches: 0, vertex_fetches: 0, synced: false, end: true },
    ]);
    let position = VertexFetch {
        destination: 0,
        source: (0, X),
        prefetch: 4,
        constant: 0,
        mini: false,
        format: FORMAT_32_32_FLOAT,
        number_format: NUMBER_FLOAT,
        swizzle: swizzle(0, 1, SELECT_ONE, SELECT_ONE),
        stride: 2,
        offset: 0,
    };
    program.extend(position.encode());
    program.extend(export(EXPORT_POSITION, MASK_ALL, VECTOR_MAX, 0, 0, 0));
    // As long as libxenon's and Direct3D's, which end in an empty slot.
    program.extend([0; 3]);
    program
}

/// Pixel shader: texture 0 at interpolator 0, converted, times
/// interpolator 1.
pub fn textured_pixel_program(conversion: TexelConversion) -> Vec<u32> {
    let mut program = Vec::new();
    control_flow(&mut program, &[
        ControlFlow::Exec { address: 2, count: 1, fetches: 1, vertex_fetches: 0, synced: false, end: false },
        ControlFlow::AllocateParameters,
        ControlFlow::Exec { address: 3, count: 1 + conversion_instructions(conversion), fetches: 0, vertex_fetches: 0, synced: false, end: true },
        ControlFlow::Nop,
    ]);
    program.extend(texture_fetch(0, 0, 0));
    convert_texel(&mut program, conversion);
    program.extend(export(0, MASK_ALL, VECTOR_MUL, 0, 1, 0));
    program
}

/// Pixel shader: texture 0 at `(2 * length(r0.xy), r0.y^2)`, converted,
/// times interpolator 1, for texture coordinates that the renderer has
/// moved by -0.5 so that the center of the gradient is at the origin. The
/// textures it samples are one row high, so only x selects a texel.
pub fn radial_pixel_program(conversion: TexelConversion) -> Vec<u32> {
    let mut program = Vec::new();
    control_flow(&mut program, &[
        ControlFlow::Exec { address: 2, count: 5, fetches: 0b1_0000, vertex_fetches: 0, synced: false, end: false },
        ControlFlow::AllocateParameters,
        ControlFlow::Exec { address: 7, count: 1 + conversion_instructions(conversion), fetches: 0, vertex_fetches: 0, synced: false, end: true },
        ControlFlow::Nop,
    ]);
    program.extend(vector(0, MASK_XY, VECTOR_MUL, 0, 0, 0));
    program.extend(scalar(0, SCALAR_ADD, 0, SWIZZLE_XYYY));
    program.extend(scalar(0, SCALAR_SQRT, 0, SWIZZLE_XXXX));
    program.extend(scalar(0, SCALAR_ADD, 0, SWIZZLE_XXXX));
    program.extend(texture_fetch(0, 0, 0));
    convert_texel(&mut program, conversion);
    program.extend(export(0, MASK_ALL, VECTOR_MUL, 0, 1, 0));
    program
}

/// Pixel shader: interpolator 1.
pub fn color_pixel_program() -> Vec<u32> {
    let mut program = Vec::new();
    control_flow(&mut program, &[
        ControlFlow::AllocateParameters,
        ControlFlow::Exec { address: 1, count: 1, fetches: 0, vertex_fetches: 0, synced: false, end: true },
    ]);
    program.extend(export(0, MASK_ALL, VECTOR_MAX, 1, 1, 0));
    program
}

/// An ALU operand: a temporary register or a float constant, read through
/// a source swizzle.
#[derive(Clone, Copy)]
enum Source {
    Register(u32, u32),
    Constant(u32, u32),
}

impl Source {
    fn index(self) -> u32 {
        match self {
            Self::Register(index, _) | Self::Constant(index, _) => index,
        }
    }

    fn swizzle(self) -> u32 {
        match self {
            Self::Register(_, swizzle) | Self::Constant(_, swizzle) => swizzle,
        }
    }

    fn is_register(self) -> u32 {
        u32::from(matches!(self, Self::Register(..)))
    }
}

/// Source swizzle selecting component `x`, `y`, `z`, `w` (0-3) into
/// components 0-3: 2 bits per component i at bits 2i, holding the selected
/// component minus i, modulo 4.
const fn source_swizzle(x: u32, y: u32, z: u32, w: u32) -> u32 {
    (x & 3) | ((y.wrapping_sub(1)) & 3) << 2 | ((z.wrapping_sub(2)) & 3) << 4 | ((w.wrapping_sub(3)) & 3) << 6
}

const X: u32 = 0;
const Y: u32 = 1;
const Z: u32 = 2;
const W: u32 = 3;
const MASK_Y: u32 = 0x2;
const MASK_Z: u32 = 0x4;
const MASK_W: u32 = 0x8;
const VECTOR_ADD: u32 = 0;
/// `a * b + c`.
const VECTOR_MULTIPLY_ADD: u32 = 11;
/// `a >= 0 ? b : c` of each component.
const VECTOR_SELECT_NOT_NEGATIVE: u32 = 13;
const VECTOR_DOT4: u32 = 15;
const VECTOR_DOT3: u32 = 16;
/// `1 / sqrt(c.w)` of the swizzled operand C.
const SCALAR_INVERSE_SQRT: u32 = 22;
/// `register * constant` of one component each (see [`Alu::scalar`]).
const SCALAR_MULTIPLY_CONSTANT: u32 = 42;
/// `constant - register` of one component each.
const SCALAR_SUBTRACT_CONSTANT: u32 = 46;
/// `1 / c.w` of the swizzled operand C.
const SCALAR_RECIPROCAL: u32 = 19;
/// Dword 1 bits that negate operand A and operand B.
const NEGATE_A: u32 = 1 << 26;
const NEGATE_B: u32 = 1 << 25;
const NEGATE_C: u32 = 1 << 24;
/// Dword 0 bit that clamps the vector result to 0 through 1.
const CLAMP_VECTOR: u32 = 1 << 24;

/// An ALU instruction with a vector and a scalar half writing the same
/// register (or export).
struct Alu {
    destination: u32,
    export: bool,
    vector: u32,
    vector_mask: u32,
    scalar: u32,
    scalar_mask: u32,
    a: Source,
    b: Source,
    c: Source,
    negate: u32,
}

impl Alu {
    /// A vector operation without a scalar half.
    fn vector(destination: u32, mask: u32, operation: u32, a: Source, b: Source, c: Source) -> Self {
        Self { destination, export: false, vector: operation, vector_mask: mask, scalar: SCALAR_NONE, scalar_mask: 0, a, b, c, negate: 0 }
    }

    /// Adds a scalar operation on operand C. The constant forms
    /// ([`SCALAR_MULTIPLY_CONSTANT`], [`SCALAR_SUBTRACT_CONSTANT`]) take
    /// constant C's component through swizzle component 3 and register
    /// r0's component through swizzle component 0, as the dashboard's text
    /// programs use them; swizzle components 1 and 2 stay at their
    /// identity, the only form observed.
    fn scalar(self, operation: u32, mask: u32) -> Self {
        Self { scalar: operation, scalar_mask: mask, ..self }
    }

    fn negate(self, negate: u32) -> Self {
        Self { negate, ..self }
    }

    fn export(self) -> Self {
        Self { export: true, ..self }
    }

    fn encode(&self) -> [u32; 3] {
        let export = if self.export { ALU_EXPORT } else { 0 };
        // The scalar half has a destination of its own.
        let scalar_destination = if self.scalar_mask != 0 { self.destination << SCALAR_DESTINATION_SHIFT } else { 0 };
        [
            self.scalar << 26 | self.scalar_mask << 20 | self.vector_mask << 16 | export | scalar_destination | self.destination,
            self.negate | self.a.swizzle() << 16 | self.b.swizzle() << 8 | self.c.swizzle(),
            self.a.is_register() << 31 | self.b.is_register() << 30 | self.c.is_register() << 29 | self.vector << 24 | self.a.index() << 16 | self.b.index() << 8 | self.c.index(),
        ]
    }
}

/// Vertex fetch constant of the pose the skin program reads.
pub const POSE_FETCH_CONSTANT: u32 = 94;
/// Dwords per skin vertex: position (3), normal (3), uv (2), color, joints,
/// weights.
pub const SKIN_VERTEX_DWORDS: u32 = 11;
/// Dwords per entry of a pose. Entry 0 is `(center x, center y, near depth,
/// rim)`, `(light direction, ambient)`, `(normal scale, diffuse)`; each
/// entry after it the three rows of a joint.
pub const POSE_ENTRY_DWORDS: u32 = 12;
/// General purpose registers the skin program uses.
pub const SKIN_REGISTERS: u32 = 33;

/// Vertex shader of a skin: blends the rows of up to four joints, fetched
/// from the pose by the joint numbers of the vertex (from 1), moves and
/// lights the vertex with them, and exports as [`vertex_program`] does. The
/// arithmetic is that of `xbox360_draw::skin::Pose`.
pub fn skin_vertex_program() -> Vec<u32> {
    use Source::Register;

    const POSITION: u32 = 1;
    const NORMAL: u32 = 2;
    const UV: u32 = 3;
    const COLOR: u32 = 4;
    const JOINTS: u32 = 5;
    const WEIGHTS: u32 = 6;
    /// The first of the three registers of the pose's first entry.
    const PARAMETERS: u32 = 7;
    /// The first of the twelve registers of the four joints' rows.
    const ROWS: u32 = 10;
    const BLENDED: u32 = 22;
    const MOVED: u32 = 25;
    const NEAR: u32 = 26;
    const SCREEN: u32 = 27;
    const TURNED: u32 = 28;
    const LENGTH: u32 = 29;
    const FACING: u32 = 30;
    const LIGHT: u32 = 31;
    const SHADE: u32 = 32;

    let stream = |destination, source, prefetch, mini, format, number_format, select, offset| {
        VertexFetch { destination, source, prefetch, constant: VERTEX_FETCH_CONSTANT, mini, format, number_format, swizzle: select, stride: SKIN_VERTEX_DWORDS, offset }.encode()
    };
    let pose = |destination, source, prefetch, mini, offset| {
        let select = swizzle(0, 1, 2, 3);
        VertexFetch { destination, source, prefetch, constant: POSE_FETCH_CONSTANT, mini, format: FORMAT_32_32_32_32_FLOAT, number_format: NUMBER_FLOAT, swizzle: select, stride: POSE_ENTRY_DWORDS, offset }.encode()
    };
    let index = (0, X);
    let vector3 = |w| swizzle(0, 1, 2, w);
    let all_four = swizzle(0, 1, 2, 3);
    // A mini fetch stays in the clause of its full fetch.
    let mut fetches = alloc::vec![
        alloc::vec![
            stream(POSITION, index, 7, false, FORMAT_32_32_32_FLOAT, NUMBER_FLOAT, vector3(SELECT_ONE), 0),
            stream(NORMAL, index, 0, true, FORMAT_32_32_32_FLOAT, NUMBER_FLOAT, vector3(SELECT_ZERO), 3),
            stream(UV, index, 0, true, FORMAT_32_32_FLOAT, NUMBER_FLOAT, swizzle(0, 1, SELECT_NONE, SELECT_NONE), 6),
        ],
        alloc::vec![
            stream(COLOR, index, 2, false, FORMAT_8_8_8_8, NUMBER_NORMALIZED, all_four, 8),
            stream(JOINTS, index, 0, true, FORMAT_8_8_8_8, NUMBER_UNSIGNED_INTEGER, all_four, 9),
            stream(WEIGHTS, index, 0, true, FORMAT_8_8_8_8, NUMBER_NORMALIZED, all_four, 10),
        ],
        // The normal's w is 0, the pose's first entry.
        alloc::vec![
            pose(PARAMETERS, (NORMAL, W), 7, false, 0),
            pose(PARAMETERS + 1, index, 0, true, 4),
            pose(PARAMETERS + 2, (NORMAL, W), 3, false, 8),
        ],
    ];
    for joint in 0..4 {
        let rows = ROWS + 3 * joint;
        fetches.push(alloc::vec![
            pose(rows, (JOINTS, joint), 7, false, 0),
            pose(rows + 1, index, 0, true, 4),
            pose(rows + 2, (JOINTS, joint), 3, false, 8),
        ]);
    }

    let identity = source_swizzle(X, Y, Z, W);
    let all = |component| source_swizzle(component, component, component, component);
    let register = |index| Register(index, identity);
    let part = |index, component| Register(index, all(component));
    let unused = register(0);
    let two = |destination, mask, operation, a, b| Alu::vector(destination, mask, operation, a, b, unused);
    let (parameters, light, scale) = (PARAMETERS, PARAMETERS + 1, PARAMETERS + 2);

    let mut alu = Vec::new();
    for row in 0..3 {
        let (rows, sum) = (ROWS + row, BLENDED + row);
        alu.push(two(sum, MASK_ALL, VECTOR_MUL, register(rows), part(WEIGHTS, X)));
        for joint in 1..4 {
            alu.push(Alu::vector(sum, MASK_ALL, VECTOR_MULTIPLY_ADD, register(rows + 3 * joint), part(WEIGHTS, joint), register(sum)));
        }
    }
    // (x, y, w) and 1 / w.
    for (row, mask) in [(0, MASK_X), (1, MASK_Y), (2, MASK_W)] {
        alu.push(two(MOVED, mask, VECTOR_DOT4, register(BLENDED + row), register(POSITION)));
    }
    alu.push(Alu::vector(NEAR, 0, VECTOR_MAX, unused, unused, part(MOVED, W)).scalar(SCALAR_RECIPROCAL, MASK_X));
    // On screen: the center, the depth and a w of 1.
    alu.push(Alu::vector(SCREEN, MASK_XY, VECTOR_MULTIPLY_ADD, register(MOVED), part(NEAR, X), register(parameters)));
    alu.push(Alu::vector(SCREEN, MASK_Z, VECTOR_MULTIPLY_ADD, part(NEAR, X), part(parameters, Z), part(POSITION, W)).negate(NEGATE_A));
    alu.push(two(SCREEN, MASK_W, VECTOR_MAX, part(POSITION, W), part(POSITION, W)));
    // The normal, 1 long and turned towards the camera.
    for (row, mask) in [(0, MASK_X), (1, MASK_Y), (2, MASK_Z)] {
        alu.push(two(TURNED, mask, VECTOR_DOT3, register(BLENDED + row), register(NORMAL)));
    }
    alu.push(two(TURNED, MASK_XYZ, VECTOR_MUL, register(TURNED), register(scale)));
    alu.push(two(LENGTH, MASK_X, VECTOR_DOT3, register(TURNED), register(TURNED)));
    alu.push(Alu::vector(LENGTH, 0, VECTOR_MAX, unused, unused, part(LENGTH, X)).scalar(SCALAR_INVERSE_SQRT, MASK_Y));
    alu.push(two(TURNED, MASK_XYZ, VECTOR_MUL, register(TURNED), part(LENGTH, Y)));
    alu.push(Alu::vector(FACING, MASK_XYZ, VECTOR_SELECT_NOT_NEGATIVE, part(TURNED, Z), register(TURNED), register(TURNED)).negate(NEGATE_C));
    // LIGHT.x = ambient + diffuse * max(dot(n, lamp), 0).
    alu.push(two(LIGHT, MASK_X, VECTOR_DOT3, register(FACING), register(light)));
    alu.push(two(LIGHT, MASK_X, VECTOR_MAX, part(LIGHT, X), part(NORMAL, W)));
    alu.push(Alu::vector(LIGHT, MASK_X, VECTOR_MULTIPLY_ADD, part(LIGHT, X), part(scale, W), part(light, W)));
    // LIGHT.y = rim * (1 - n.z)^3 * (1 - alpha).
    alu.push(two(LIGHT, MASK_Y, VECTOR_ADD, part(POSITION, W), part(FACING, Z)).negate(NEGATE_B));
    alu.push(two(LIGHT, MASK_Z, VECTOR_MUL, part(LIGHT, Y), part(LIGHT, Y)));
    alu.push(two(LIGHT, MASK_Y, VECTOR_MUL, part(LIGHT, Z), part(LIGHT, Y)));
    alu.push(two(LIGHT, MASK_Y, VECTOR_MUL, part(LIGHT, Y), part(parameters, W)));
    alu.push(two(LIGHT, MASK_Z, VECTOR_ADD, part(POSITION, W), part(COLOR, W)).negate(NEGATE_B));
    alu.push(two(LIGHT, MASK_Y, VECTOR_MUL, part(LIGHT, Y), part(LIGHT, Z)));
    alu.push(Alu::vector(SHADE, MASK_XYZ, VECTOR_MULTIPLY_ADD, register(COLOR), part(LIGHT, X), part(LIGHT, Y)));
    alu.push(two(SHADE, MASK_W, VECTOR_MAX, register(COLOR), register(COLOR)));

    let position = two(EXPORT_POSITION, MASK_ALL, VECTOR_MAX, register(SCREEN), register(SCREEN)).export().encode();
    let coordinates = two(0, MASK_XY, VECTOR_MAX, register(UV), register(UV)).export().encode();
    let mut color = two(1, MASK_ALL, VECTOR_MAX, register(SHADE), register(SHADE)).export().encode();
    color[0] |= CLAMP_VECTOR;

    // Clauses of instructions: the fetches, the arithmetic six at a time,
    // then each export after its allocation.
    let clauses: Vec<(bool, Vec<[u32; 3]>)> = fetches
        .into_iter()
        .map(|clause| (true, clause))
        .chain(alu.chunks(6).map(|clause| (false, clause.iter().map(Alu::encode).collect())))
        .collect();
    // One control flow instruction per clause, two allocations and two
    // export clauses, two to an address.
    let control = (clauses.len() + 4).div_ceil(2) as u32;
    let mut address = control;
    let mut flow = Vec::new();
    let mut body = Vec::new();
    let mut clause = |flow: &mut Vec<ControlFlow>, is_fetch: bool, instructions: &[[u32; 3]], end: bool| {
        let count = instructions.len() as u32;
        let mask = if is_fetch { (1 << count) - 1 } else { 0 };
        let synced = address != control;
        flow.push(ControlFlow::Exec { address, count, fetches: mask, vertex_fetches: mask, synced, end });
        body.extend(instructions.iter().flatten().copied());
        address += count;
    };
    for (is_fetch, instructions) in &clauses {
        clause(&mut flow, *is_fetch, instructions, false);
    }
    flow.push(ControlFlow::AllocatePosition);
    clause(&mut flow, false, &[position], false);
    flow.push(ControlFlow::AllocateParameters);
    clause(&mut flow, false, &[coordinates, color], true);

    let mut program = Vec::new();
    control_flow(&mut program, &flow);
    program.extend(body);
    program
}

/// Pixel constants the text shadow program reads.
pub const SHADOW_COLOR_CONSTANT: u32 = 2;
/// Smallest denominator used to convert a premultiplied shadow source.
pub const SHADOW_ALPHA_EPSILON: f32 = 1.0 / 65_536.0;
/// `(1 / texture width, 1 / texture height, alpha epsilon, 1)`.
pub const SHADOW_OFFSET_CONSTANT: u32 = 3;

/// Which source the shadow program outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowOutput {
    /// Premultiplied color, from a premultiplied vertex color.
    Premultiplied,
    /// Straight color, from a straight vertex color.
    Straight,
}

/// Pixel shader of a textured command with a drop shadow (`TextShadow`):
/// texture 0 alpha at interpolator 0 (`t0`) and one texel up and left of
/// it (`t1`), the vertex color `v` in interpolator 1, the straight shadow
/// color `c` in [`SHADOW_COLOR_CONSTANT`]. With `g = t0 * v.a` and `s = t1
/// * c.a`: alpha `1 - (1 - g)(1 - s)`, color `t0 * v.rgb + s(1 - g) c.rgb`
/// (premultiplied output) or `(g * v.rgb + s(1 - g) c.rgb) / alpha`
/// (straight output). The arithmetic follows the dashboard's text shadow
/// program (xui-text.md).
pub fn shadow_pixel_program(output: ShadowOutput) -> Vec<u32> {
    use Source::Constant;
    use Source::Register;

    let identity = source_swizzle(X, Y, Z, W);
    let all = |component| source_swizzle(component, component, component, component);
    let xyz = source_swizzle(X, Y, Z, Z);
    let xy = source_swizzle(X, Y, Y, Y);
    let unused = Register(0, identity);


    let mut alu = Vec::new();
    if output == ShadowOutput::Premultiplied {
        // r3.rgb = t0 * v.rgb
        alu.push(Alu::vector(3, MASK_XYZ, VECTOR_MUL, Register(0, all(Y)), Register(1, xyz), unused));
    }
    // r0.y = g; r0.z = r0.x * c.w = s
    alu.push(
        Alu::vector(0, MASK_Y, VECTOR_MUL, Register(0, all(Y)), Register(1, all(W)), Constant(SHADOW_COLOR_CONSTANT, identity))
            .scalar(SCALAR_MULTIPLY_CONSTANT, MASK_Z),
    );
    // r0.w = 1 - s; r0.x = 1 - g
    alu.push(
        Alu::vector(
            0,
            MASK_W,
            VECTOR_ADD,
            Register(0, all(Z)),
            Constant(SHADOW_OFFSET_CONSTANT, all(W)),
            Constant(SHADOW_OFFSET_CONSTANT, source_swizzle(Y, Y, Z, W)),
        )
        .negate(NEGATE_A)
        .scalar(SCALAR_SUBTRACT_CONSTANT, MASK_X),
    );
    // r3.w = 1 - (1 - g)(1 - s)
    alu.push(
        Alu::vector(
            3,
            MASK_W,
            VECTOR_MULTIPLY_ADD,
            Register(0, all(X)),
            Register(0, all(W)),
            Constant(SHADOW_OFFSET_CONSTANT, all(W)),
        )
        .negate(NEGATE_A),
    );
    match output {
        ShadowOutput::Premultiplied => {
            // r0.x = s(1 - g)
            alu.push(Alu::vector(0, MASK_X, VECTOR_MUL, Register(0, all(Z)), Register(0, all(X)), unused));
            // r3.rgb = r0.x * c.rgb + r3.rgb
            alu.push(Alu::vector(3, MASK_XYZ, VECTOR_MULTIPLY_ADD, Register(0, all(X)), Constant(SHADOW_COLOR_CONSTANT, xyz), Register(3, xyz)));
        }
        ShadowOutput::Straight => {
            // r2.w = max(alpha, epsilon)
            alu.push(Alu::vector(
                2,
                MASK_W,
                VECTOR_MAX,
                Register(3, all(W)),
                Constant(SHADOW_OFFSET_CONSTANT, all(Z)),
                unused,
            ));
            // r0.x = s(1 - g); r0.z = 1 / r2.w
            alu.push(
                Alu::vector(0, MASK_X, VECTOR_MUL, Register(0, all(Z)), Register(0, all(X)), Register(2, all(W)))
                    .scalar(SCALAR_RECIPROCAL, MASK_Z),
            );
            // r2.xy = (g, s(1 - g)) / alpha
            alu.push(Alu::vector(
                2,
                MASK_XY,
                VECTOR_MUL,
                Register(0, source_swizzle(Y, X, X, X)),
                Register(0, all(Z)),
                Constant(0, identity),
            ));
            // r0.rgb = r2.y * c.rgb
            alu.push(Alu::vector(
                0,
                MASK_XYZ,
                VECTOR_MUL,
                Register(2, all(Y)),
                Constant(SHADOW_COLOR_CONSTANT, xyz),
                Constant(0, identity),
            ));
            // r3.rgb = r2.x * v.rgb + r0.rgb
            alu.push(Alu::vector(
                3,
                MASK_XYZ,
                VECTOR_MULTIPLY_ADD,
                Register(2, all(X)),
                Register(1, xyz),
                Register(0, xyz),
            ));
        }
    }
    let body = alu.len() as u32;
    let body_address = 5;

    let mut program = Vec::new();
    if body <= 6 {
        control_flow(&mut program, &[
            ControlFlow::Exec { address: 2, count: 3, fetches: 0b110, vertex_fetches: 0, synced: false, end: false },
            ControlFlow::AllocateParameters,
            ControlFlow::Exec { address: body_address, count: body, fetches: 0, vertex_fetches: 0, synced: false, end: false },
            ControlFlow::Exec { address: body_address + body, count: 1, fetches: 0, vertex_fetches: 0, synced: false, end: true },
        ]);
    } else {
        control_flow(&mut program, &[
            ControlFlow::Exec { address: 2, count: 3, fetches: 0b110, vertex_fetches: 0, synced: false, end: false },
            ControlFlow::AllocateParameters,
            ControlFlow::Exec { address: body_address, count: 6, fetches: 0, vertex_fetches: 0, synced: false, end: false },
            ControlFlow::Exec { address: body_address + 6, count: body - 5, fetches: 0, vertex_fetches: 0, synced: false, end: true },
        ]);
    }
    // r2.xy = r0.xy - offset
    program.extend(
        Alu::vector(2, MASK_XY, VECTOR_ADD, Register(0, xy), Constant(SHADOW_OFFSET_CONSTANT, xy), unused).negate(NEGATE_B).encode(),
    );
    // r0.y = t0 (alpha at r0), r0.x = t1 (alpha at r2)
    program.extend(alpha_fetch(0, 0, Y));
    program.extend(alpha_fetch(0, 2, X));
    for instruction in &alu {
        program.extend(instruction.encode());
    }
    program.extend(Alu::vector(0, MASK_ALL, VECTOR_MAX, Register(3, identity), Register(3, identity), unused).export().encode());
    program
}

/// Texture fetch of texture 0 at register `source` that writes the texel's
/// alpha to `component` of `destination` and leaves the others.
fn alpha_fetch(destination: u32, source: u32, component: u32) -> [u32; 3] {
    let mut select = [SELECT_NONE; 4];
    select[component as usize] = W;
    let [word0, _, word2] = texture_fetch(destination, source, 0);
    [word0, swizzle(select[0], select[1], select[2], select[3]) | TEXTURE_FETCH_FILTER_BITS, word2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_are_whole_instructions_after_their_control_flow() {
        for (program, control) in [(vertex_program(), 9), (textured_pixel_program(TexelConversion::Unchanged), 6), (color_pixel_program(), 3)] {
            assert_eq!(program.len() % 3, 0);
            assert!(program.len() > control);
        }
    }

    #[test]
    fn the_skin_program_runs_every_instruction_once_and_in_order() {
        let program = skin_vertex_program();
        let control = (program[0] & 0xfff) as usize;
        let mut next = control;
        let mut fetches = 0;
        for triple in program[..control * 3].chunks_exact(3) {
            let low = u64::from(triple[0]) | (u64::from(triple[1] & LOW_HALF) << 32);
            let high = u64::from(triple[1] >> 16) | (u64::from(triple[2]) << 16);
            for instruction in [low, high] {
                if !matches!(instruction >> 44, 1 | 2) {
                    continue;
                }
                let (address, count) = ((instruction & 0xfff) as usize, (instruction >> 12 & 7) as usize);
                assert_eq!(address, next);
                assert!((1..=6).contains(&count));
                let marked = (instruction >> 28 & 0xf).count_ones() as usize;
                assert!(marked == 0 || (marked == count && count <= 4));
                fetches += marked;
                next += count;
            }
        }
        assert_eq!(next * 3, program.len());
        // Six of the vertex, three of the pose's first entry, three a joint.
        assert_eq!(fetches, 21);
    }

    #[test]
    fn a_scalar_result_goes_to_the_instruction_s_register() {
        let value = Source::Register(3, 0);
        let word = Alu::vector(26, 0, VECTOR_MAX, value, value, value).scalar(SCALAR_RECIPROCAL, MASK_X).encode()[0];
        assert_eq!(word >> SCALAR_DESTINATION_SHIFT & 0x3f, 26);
        assert_eq!(word & 0x3f, 26);
    }

    #[test]
    fn premultiply_adds_one_instruction_to_the_final_exec() {
        let programs: [(fn(TexelConversion) -> Vec<u32>, usize, usize); 2] = [(textured_pixel_program, 6, 2), (radial_pixel_program, 6, 6)];
        for (program, control, instructions) in programs {
            let unchanged = program(TexelConversion::Unchanged);
            let premultiplied = program(TexelConversion::Premultiply);
            assert_eq!(unchanged.len(), control + 3 * instructions);
            assert_eq!(premultiplied.len(), control + 3 * (instructions + 1));
            // The final exec is instruction A of the second control flow
            // pair: dword 3, count in bits 12-15.
            let exec_count = |program: &[u32]| program[3] >> 12 & 0xf;
            assert_eq!(exec_count(&premultiplied), exec_count(&unchanged) + 1);
        }
    }

    #[test]
    fn exec_addresses_point_past_the_control_flow() {
        // The vertex program's three control flow triplets occupy addresses 0-2.
        let program = vertex_program();
        assert_eq!(program[0] & 0xfff, 3);
        assert_eq!((program[0] >> 12) & 0xf, 3);
    }

    #[test]
    fn control_flow_pairs_split_instruction_b_across_dwords() {
        let mut program = Vec::new();
        control_flow(&mut program, &[ControlFlow::Nop, ControlFlow::Exec { address: 7, count: 1, fetches: 0, vertex_fetches: 0, synced: false, end: true }]);
        assert_eq!(program, [0, 0x1007 << 16, 0x2200_0000]);
    }

    #[test]
    fn shadow_execs_keep_the_hardware_instruction_limit() {
        let counts = |program: &[u32]| (program[3] >> 12 & 0xf, program[4] >> 28);

        assert_eq!(counts(&shadow_pixel_program(ShadowOutput::Premultiplied)), (6, 1));
        assert_eq!(counts(&shadow_pixel_program(ShadowOutput::Straight)), (6, 3));
    }
}
