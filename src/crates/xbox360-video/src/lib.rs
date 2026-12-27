//! Scanout of CPU-rendered frames for a title. [`Display`] owns the GPU
//! command processor the way Direct3D does (`VdInitializeEngines` with the
//! kernel's microcode, a ring of its own, `VdSwap`) and flips between two
//! tiled front buffers of the current display size at vertical blank.
//! Dropping it gives the engines back so the console returns to the shell.

#![no_std]
// Other targets build the tiling and its tests only.
#![cfg_attr(not(target_os = "xbox360"), allow(dead_code, unused_imports))]

#[cfg(target_os = "xbox360")]
mod fetch;
#[cfg(target_os = "xbox360")]
pub mod memory;
#[cfg(target_os = "xbox360")]
pub mod ring;
mod error;
mod tiling;

#[cfg(target_os = "xbox360")]
pub use self::console::BackBuffer;
#[cfg(target_os = "xbox360")]
pub use self::console::Display;
#[cfg(target_os = "xbox360")]
pub use self::console::ShaderEpoch;
#[cfg(target_os = "xbox360")]
pub use self::console::ShaderOwner;
#[cfg(target_os = "xbox360")]
pub use self::console::SystemPicture;
#[cfg(target_os = "xbox360")]
pub use self::console::Takeover;
pub use self::error::BufferKind;
pub use self::error::DisplayError;

/// Dwords of packets the scaler set-up may take, as D3D allows.
pub const SCALER_DWORDS: usize = 200;

/// The arguments of `VdInitializeScalerCommandBuffer` for one pair of front
/// buffer and output sizes. Origins and sizes are x or width in the high
/// half.
pub struct Scaler {
    pub source_origin: u32,
    pub source_size: u32,
    pub destination_origin: u32,
    pub destination_size: u32,
    pub front_buffer_size: u32,
    pub vertical_filter: u32,
    pub horizontal_filter: u32,
    pub capacity: u32,
    pub vertical: [u32; 4],
    pub horizontal: [u32; 4],
    pub parameters: [u32; 352],
}

/// Size of a frame in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameSize {
    pub width: u32,
    pub height: u32,
}

/// The part of the display surface that the scaler shows, in surface
/// pixels: columns `left..right`, rows `top..bottom`. With a 4:3 video mode
/// on a 1280x720 surface the kernel reports columns 160..1120.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayWindow {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl DisplayWindow {
    /// `None` unless the window starts on a tile and lies inside `surface`.
    fn tiled(self, surface: FrameSize) -> Option<TiledWindow> {
        let inside = self.left < self.right && self.top < self.bottom && self.right <= surface.width && self.bottom <= surface.height;
        let aligned = self.left % tiling::TILE_EDGE == 0 && self.top % tiling::TILE_EDGE == 0;
        (inside && aligned).then(|| TiledWindow {
            tile_x: self.left / tiling::TILE_EDGE,
            tile_y: self.top / tiling::TILE_EDGE,
            size: FrameSize { width: self.right - self.left, height: self.bottom - self.top },
        })
    }
}

/// A [`DisplayWindow`] that starts on a tile.
#[derive(Clone, Copy, Debug)]
struct TiledWindow {
    tile_x: u32,
    tile_y: u32,
    size: FrameSize,
}

/// Borrowed pixels: `size.height` rows of `stride` pixels, of which the
/// first `size.width` are visible. Each pixel is a `u32` with red in bits
/// 0-7, green in 8-15 and blue in 16-23; bits 24-31 (alpha) are ignored.
#[derive(Clone, Copy)]
pub struct FrameView<'a> {
    pixels: &'a [u32],
    size: FrameSize,
    stride: u32,
}

impl<'a> FrameView<'a> {
    /// `None` when `stride` is less than the width or `pixels` is too short.
    pub fn new(pixels: &'a [u32], size: FrameSize, stride: u32) -> Option<Self> {
        let needed = match size.height {
            0 => 0,
            rows => (rows as usize - 1).checked_mul(stride as usize)?.checked_add(size.width as usize)?,
        };
        (stride >= size.width && pixels.len() >= needed).then_some(Self { pixels, size, stride })
    }

    pub fn size(&self) -> FrameSize {
        self.size
    }
}

#[cfg(target_os = "xbox360")]
mod console {
    use core::sync::atomic::AtomicBool;
    use core::sync::atomic::AtomicU32;
    use core::sync::atomic::Ordering;

    use xbox360_sys::mmio::GpuRegisters;
    use xbox360_sys::processor;
    use xbox360_sys::xboxkrnl::DisplayInformation;
    use xbox360_sys::xboxkrnl::KeEnterCriticalRegion;
    use xbox360_sys::xboxkrnl::KeLeaveCriticalRegion;
    use xbox360_sys::xboxkrnl::SystemCommandBuffer;
    use xbox360_sys::xboxkrnl::VdGetCurrentDisplayInformation;
    use xbox360_sys::xboxkrnl::VdGetSystemCommandBuffer;
    use xbox360_sys::xboxkrnl::VdInitializeEngines;
    use xbox360_sys::xboxkrnl::MemoryRegion;
    use xbox360_sys::xboxkrnl::MmFreePhysicalMemory;
    use xbox360_sys::xboxkrnl::MmGetPhysicalAddress;
    use xbox360_sys::xboxkrnl::MmQueryAddressProtect;
    use xbox360_sys::xboxkrnl::PageProtection;
    use xbox360_sys::xboxkrnl::VdPersistDisplay;
    use xbox360_sys::xboxkrnl::VdSetDisplayMode;
    use xbox360_sys::xboxkrnl::VdInitializeScalerCommandBuffer;
    use xbox360_sys::xboxkrnl::VdRetrainEDRAM;
    use xbox360_sys::xboxkrnl::VdRetrainEDRAMWorker;
    use xbox360_sys::xboxkrnl::KeDelayExecutionThread;
    use xbox360_sys::xboxkrnl::KeFlushCacheRange;
    use xbox360_sys::xboxkrnl::ProcessorMode;
    use xbox360_sys::xboxkrnl::VdShutdownEngines;
    use xbox360_sys::xboxkrnl::VdSwap;

    use super::BufferKind;
    use super::DisplayError;
    use super::DisplayWindow;
    use super::TiledWindow;
    use super::FrameSize;
    use super::FrameView;
    use super::SCALER_DWORDS;
    use super::Scaler;
    use super::fetch;
    use super::memory::Caching;
    use super::memory::GpuAddress;
    use super::memory::PhysicalBuffer;
    use super::ring::OPCODE_REGISTER_READ_MODIFY_WRITE;
    use super::ring::Ring;
    use super::ring::SwapIdentifier;
    use super::ring::type0;
    use super::ring::type3;
    use super::tiling;
    use super::tiling::TILE_EDGE;

    /// Display controller registers that D3D's present writes.
    const SCANOUT_CONTROL: u16 = 0x1841;
    const SCANOUT_ADDRESS: u16 = 0x1844;
    const SCANOUT_UPDATE: u16 = 0x1851;
    /// Set from a write of `SCANOUT_ADDRESS` outside vertical blank until the
    /// controller latches it at the next blank.
    const UPDATE_PENDING: u32 = 1 << 0;
    /// Set from the latch for about 3 ms. A write while it is set takes
    /// effect at once.
    const UPDATE_TAKEN: u32 = 1 << 1;
    /// D3D writes 0 for 8:8:8:8 front buffers and 3 for 2:10:10:10.
    const SCANOUT_FORMAT_1930: u16 = 0x1930;
    /// `SCANOUT_CONTROL` bits 8-10: 0 selects 8:8:8:8, 1 2:10:10:10.
    const SCANOUT_CONTROL_KEEP: u32 = 0xffff_f8ff;
    const SCANOUT_CONTROL_2_10_10_10: u32 = 1 << 8;

    /// Dwords that `VdSwap` writes.
    const SWAP_DWORDS: u32 = 64;
    /// Scanout register writes behind the swap.
    const FLIP_DWORDS: u32 = 2 + 4 + 2;

    /// The flags D3D gives `VdSetDisplayMode` for an 8:8:8:8 front buffer in
    /// the default color space.
    const DISPLAY_MODE_FLAGS: u32 = 0x4000_0000;
    /// The display controller register that D3D clears bit 0 of after the
    /// first swap that follows a mode change.
    const SCREEN_BLANK: u32 = 0x1e4e;

    /// Display controller registers D3D writes around a scaler change, under
    /// the names the Radeon register set suggests: the scaler's enable and
    /// update lock, and the surface update lock and flip control.
    const SCALER_ENABLE: u16 = 0x1964;
    const SCALER_UPDATE: u16 = 0x1973;
    const SURFACE_UPDATE_LOCK: u16 = 0x1838;
    const FLIP_CONTROL: u16 = 0x1852;
    const SCALER_LOCKED: u32 = 0x0001_0000;
    /// The colour lookup table every scanned out pixel goes through: the
    /// table's mode and index, which channels a write reaches, and a write of
    /// one entry as three 10-bit channels.
    const LUT_MODE: u16 = 0x1921;
    const LUT_INDEX: u16 = 0x1922;
    const LUT_COLOR: u16 = 0x1925;
    const LUT_WRITE_MASK: u16 = 0x1927;
    const OPCODE_CONDITIONAL_WRITE: u8 = 0x45;
    const WRITE_ALWAYS: u32 = 7;
    /// Wait packet: until the register and the mask equal the value.
    const OPCODE_WAIT: u8 = 0x3c;
    const WAIT_REGISTER_EQUAL: u32 = 3;

    /// Command capacity D3D gives each `VdRetrainEDRAM` step, in dwords.
    const RETRAIN_COMMAND_DWORDS: u32 = 0x1000;
    /// Work area D3D gives `VdRetrainEDRAM` (on its stack).
    const RETRAIN_WORK_BYTES: usize = 0x800;

    #[repr(C, align(16))]
    struct RetrainWork([u8; RETRAIN_WORK_BYTES]);

    /// When D3D retrains, as the `VdRetrainEDRAM` flags it passes then.
    #[derive(Clone, Copy, PartialEq, Eq)]
    #[repr(u32)]
    enum Retraining {
        AfterSwap = 0,
        AtInit = 1,
    }

    /// Set while a `Display` owns the GPU engines. `VdInitializeEngines`
    /// traps when they are already owned.
    static ENGINES_OWNED: AtomicBool = AtomicBool::new(false);

    /// Source of [`ShaderEpoch`] values.
    static NEXT_EPOCH: AtomicU32 = AtomicU32::new(0);

    /// Source of [`ShaderOwner`] values.
    static NEXT_OWNER: AtomicU32 = AtomicU32::new(0);

    /// What the last flip showed in place of its frame, while the system
    /// draws one of its menus: the frame with the menu on it, in a buffer of
    /// the system's own.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SystemPicture {
        /// Physical address of the buffer.
        pub address: u32,
        /// Its address for the processor.
        pub base: u32,
        /// Whether the processor may write to it.
        pub writable: bool,
        /// Its texel format, as a fetch constant has it.
        pub format: u32,
        pub width: u32,
        pub height: u32,
        /// The system also gave scaler settings of its own. They are not
        /// read: see [`Display::set_system_scalers`].
        pub own_scaling: bool,
    }

    impl SystemPicture {
        /// Its length in words: rows are whole tiles wide.
        fn words(self) -> u32 {
            self.width.next_multiple_of(TILE_EDGE) * self.height
        }
    }

    /// Pixels of a system picture that are marked to see it drawn again.
    const PICTURE_MARKS: u32 = 256;

    /// Flips to keep the title's own frame on screen while waiting to see a
    /// newly handed over picture drawn.
    const PICTURE_HOLD: u32 = 12;

    /// The texel format of a 2:10:10:10 front buffer.
    const FORMAT_2_10_10_10: u32 = 7;

    /// Identifies a period in which the shader programs a renderer loaded
    /// stay loaded. A new one starts when the engines are taken, when a flip
    /// runs the system command buffer, whose commands are the system's, and
    /// when another renderer claims the shaders.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ShaderEpoch(u32);

    /// A renderer that loads shader programs through a [`Display`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ShaderOwner(u32);

    impl ShaderOwner {
        pub fn new() -> Self {
            Self(NEXT_OWNER.fetch_add(1, Ordering::Relaxed))
        }
    }

    impl Default for ShaderOwner {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ShaderEpoch {
        fn next() -> Self {
            Self(NEXT_EPOCH.fetch_add(1, Ordering::Relaxed))
        }
    }

    struct FrontBuffer {
        memory: PhysicalBuffer,
        fetch_constant: [u32; 6],
    }

    struct Surface {
        buffers: [FrontBuffer; 2],
        pitch_tiles: u32,
        window: TiledWindow,
    }

    impl Surface {
        fn current() -> Result<Self, DisplayError> {
            let mut information = DisplayInformation::new();
            // SAFETY: the block is 0x58 writable bytes.
            unsafe { VdGetCurrentDisplayInformation(information.as_mut_ptr()) };
            let size = FrameSize {
                width: u32::from(information.surface_width),
                height: u32::from(information.surface_height),
            };
            if size.width == 0 || size.height == 0 || size.width % TILE_EDGE != 0 {
                return Err(DisplayError::UnsupportedMode { size });
            }
            let window = DisplayWindow {
                left: information.left,
                top: information.top,
                right: information.right,
                bottom: information.bottom,
            };
            let window = window
                .tiled(size)
                .ok_or(DisplayError::UnsupportedWindow {
                    surface: size,
                    window,
                })?;
            Self::with_window(size, window)
        }

        /// Front buffers for a `size` surface, all of it shown.
        fn of_size(size: FrameSize) -> Result<Self, DisplayError> {
            let window = TiledWindow { tile_x: 0, tile_y: 0, size };
            Self::with_window(size, window)
        }

        fn with_window(size: FrameSize, window: TiledWindow) -> Result<Self, DisplayError> {
            let pitch_tiles = size.width.div_ceil(TILE_EDGE);
            let tiles_high = size.height.div_ceil(TILE_EDGE);
            let bytes = pitch_tiles * tiles_high * TILE_EDGE * TILE_EDGE * 4;
            let front_buffer = || {
                let mut memory = PhysicalBuffer::new(bytes, Caching::WriteCombined).ok_or(
                    DisplayError::OutOfMemory {
                        buffer: BufferKind::FrontBuffer,
                    },
                )?;
                memory.words().fill(0);
                let fetch_constant = fetch::front_buffer(
                    memory.virtual_address(0),
                    pitch_tiles,
                    size.width,
                    size.height,
                );
                Ok(FrontBuffer {
                    memory,
                    fetch_constant,
                })
            };

            Ok(Self {
                buffers: [front_buffer()?, front_buffer()?],
                pitch_tiles,
                window,
            })
        }
    }

    /// A submitted flip.
    #[derive(Clone, Copy)]
    struct Flip {
        identifier: SwapIdentifier,
        address: GpuAddress,
    }

    /// The buffer the next frame goes to, for a GPU renderer that resolves
    /// into it: tiled 32 bpp, B, G, R, X, `pitch` pixels per row.
    #[derive(Clone, Copy, Debug)]
    pub struct BackBuffer {
        pub address: GpuAddress,
        pub size: FrameSize,
        pub pitch: u32,
    }

    pub struct Display {
        ring: Ring,
        buffers: [FrontBuffer; 2],
        /// Index of the buffer the next frame is drawn into.
        back: usize,
        /// Tiles per surface row.
        pitch_tiles: u32,
        window: TiledWindow,
        pending: Option<Flip>,
        shader_epoch: ShaderEpoch,
        shader_owner: Option<ShaderOwner>,
        /// Set until the screen has been taken over after the first flip.
        first_flip: bool,
        scaler: Option<&'static Scaler>,
        /// What happened then.
        takeover: Option<Takeover>,
        /// What the last flip showed in place of its frame.
        system: Option<SystemPicture>,
        /// Flips left that keep the title's frame on screen instead of a
        /// system picture that has not been seen drawn.
        hold: u32,
        /// Scalers for the system's pictures, which have sizes of their own.
        system_scalers: &'static [&'static Scaler],
        /// The front buffer size the scaler is set for.
        scaled: u32,
    }

    /// What taking over the screen reported.
    #[derive(Clone, Copy, Debug)]
    pub struct Takeover {
        /// Dwords of scaler packets the kernel wrote; 0 without a scaler.
        pub scaler_dwords: u32,
        /// What `VdPersistDisplay` returned, and the block it filled in.
        pub kept: u32,
        pub previous: [u32; 4],
    }

    impl Display {
        /// Take the GPU and set up two front buffers of the current display
        /// surface size. Frames have the size of the part of the surface
        /// that is displayed.
        /// With a `scaler` the frames have its front buffer's size; without
        /// one they have the size of the surface the last title left.
        pub fn new(scaler: Option<&'static Scaler>) -> Result<Self, DisplayError> {
            if ENGINES_OWNED.swap(true, Ordering::AcqRel) {
                return Err(DisplayError::AlreadyOpen);
            }
            // Null microcode selects the kernel's own. No shutdown callback.
            // A title that ends without dropping the `Display` needs no
            // termination notification: the kernel's title cleanup shuts the
            // engines down when the title still owns them.
            // SAFETY: the engines are not owned (checked above).
            unsafe { VdInitializeEngines(0, 0, 0, core::ptr::null(), core::ptr::null()) };
            let Some(ring) = Ring::new() else {
                release_engines();
                return Err(DisplayError::OutOfMemory { buffer: BufferKind::Ring });
            };
            let surface = match scaler {
                Some(scaler) => Surface::of_size(FrameSize {
                    width: scaler.front_buffer_size >> 16,
                    height: scaler.front_buffer_size & 0xffff,
                }),
                None => Surface::current(),
            };
            let Surface {
                buffers,
                pitch_tiles,
                window,
            } = match surface {
                Ok(surface) => surface,
                Err(error) => {
                    release_engines();
                    return Err(error);
                }
            };
            let mut display = Self { ring, buffers, back: 0, pitch_tiles, window, pending: None, shader_epoch: ShaderEpoch::next(), shader_owner: None, first_flip: true, scaler, takeover: None, system: None, hold: 0, system_scalers: &[], scaled: scaler.map_or(0, |scaler| scaler.front_buffer_size) };
            display.retrain_edram(Retraining::AtInit);
            Ok(display)
        }

        /// Rebuild the front buffers for the kernel's current display
        /// surface without releasing the GPU engines.
        pub fn reset(&mut self) -> Result<(), DisplayError> {
            let Surface {
                buffers,
                pitch_tiles,
                window,
            } = Surface::current()?;

            self.wait_for_flip();
            let shown = self.buffers[self.back ^ 1].fetch_constant;
            self.submit_flip(GpuAddress(0), &shown);
            self.wait_for_flip();

            self.buffers = buffers;
            self.back = 0;
            self.pitch_tiles = pitch_tiles;
            self.window = window;
            self.pending = None;
            self.shader_epoch = ShaderEpoch::next();
            self.shader_owner = None;

            Ok(())
        }

        /// D3D's EDRAM retraining step (`D3D_RetrainEDRAM` 0x92132310), run
        /// when the device is created and after every swap. The kernel
        /// reports retraining due only while its training count is 0 (it
        /// was 1 when this title started on a development kit), so the
        /// usual cost is one call that returns at once.
        fn retrain_edram(&mut self, when: Retraining) {
            let mut work = RetrainWork([0; RETRAIN_WORK_BYTES]);
            let flags = when as u32;
            // SAFETY: no preconditions; paired with the leave below.
            unsafe { KeEnterCriticalRegion() };
            if when == Retraining::AtInit {
                // SAFETY: the argument is unused by the kernel.
                unsafe { VdRetrainEDRAMWorker(0) };
            }
            let mut state = 0u32;
            let mut commands: *mut u32 = core::ptr::null_mut();
            // SAFETY: the first step writes only `state`.
            let due = unsafe { VdRetrainEDRAM(flags, &mut commands, RETRAIN_COMMAND_DWORDS, &mut state, work.0.as_mut_ptr(), RETRAIN_WORK_BYTES as u32) };
            if due != 0 {
                if when == Retraining::AfterSwap {
                    self.ring.block_until_idle();
                }
                loop {
                    let words = self.ring.reserve(RETRAIN_COMMAND_DWORDS);
                    let start = words.as_mut_ptr();
                    let mut cursor = start;
                    // SAFETY: `words` holds the capacity passed; the kernel
                    // advances `cursor` past what it wrote.
                    let more = unsafe { VdRetrainEDRAM(flags, &mut cursor, RETRAIN_COMMAND_DWORDS, &mut state, work.0.as_mut_ptr(), RETRAIN_WORK_BYTES as u32) };
                    let written = (cursor as usize - start as usize) / 4;
                    self.ring.commit(written as u32);
                    // The next step reads the results on the CPU.
                    self.ring.block_until_idle();
                    if more == 0 {
                        break;
                    }
                }
                // What the kernel's commands leave loaded is not known.
                self.shader_epoch = ShaderEpoch::next();
            }
            // SAFETY: entered above.
            unsafe { KeLeaveCriticalRegion() };
        }

        /// The size of the frames: the displayed part of the surface.
        pub fn size(&self) -> FrameSize {
            self.window.size
        }

        /// Byte offset of the window's first pixel in a front buffer.
        fn window_offset(&self) -> u32 {
            (self.window.tile_y * self.pitch_tiles + self.window.tile_x) * TILE_EDGE * TILE_EDGE * 4
        }

        /// The shader epoch for `owner`, which is about to load or use
        /// shader programs: programs it loaded under another one must be
        /// loaded again.
        pub fn claim_shaders(&mut self, owner: ShaderOwner) -> ShaderEpoch {
            if self.shader_owner != Some(owner) {
                self.shader_owner = Some(owner);
                self.shader_epoch = ShaderEpoch::next();
            }
            self.shader_epoch
        }

        /// Draw `frame` into the back buffer and flip to it at the next
        /// vertical blank. Waits for the previous flip to take effect first,
        /// so the buffer drawn into is never on screen. Parts of the window
        /// outside `frame` are black.
        pub fn present(&mut self, frame: FrameView<'_>) {
            self.wait_for_flip();
            let offset = self.window_offset() as usize / 4;
            let window = self.window;
            let back = &mut self.buffers[self.back];
            let source = tiling::SourceImage {
                pixels: frame.pixels,
                width: frame.size.width,
                height: frame.size.height,
                stride: frame.stride,
            };
            let target = tiling::TiledTarget {
                pitch_tiles: self.pitch_tiles,
                tiles_wide: window.size.width.div_ceil(TILE_EDGE),
                tiles_high: window.size.height.div_ceil(TILE_EDGE),
            };
            if let Some(words) = back.memory.words().get_mut(offset..) {
                tiling::tile_image(words, target, source);
            }
            let address = back.memory.physical();
            let fetch_constant = back.fetch_constant;
            self.submit_flip(address, &fetch_constant);
            self.back ^= 1;
        }

        /// Start a frame that the GPU renders: waits until the previous flip
        /// has taken effect, so the returned buffer is off screen. Commands
        /// that fill it go to `ring`; [`Self::present_gpu_frame`] flips to it.
        pub fn begin_gpu_frame(&mut self) -> (BackBuffer, &mut Ring) {
            self.wait_for_flip();
            let back = BackBuffer {
                address: GpuAddress(self.buffers[self.back].memory.physical().0 + self.window_offset()),
                size: self.window.size,
                pitch: self.pitch_tiles * TILE_EDGE,
            };
            (back, &mut self.ring)
        }

        /// How many of up to 1024 pixels sampled from the last flipped
        /// buffer are not zero, to tell a frame that was never written from
        /// a dark picture. Call once the GPU has finished the frame.
        pub fn sample_shown(&mut self) -> usize {
            let words = self.buffers[self.back ^ 1].memory.words();
            let step = (words.len() / 1024).max(1);
            words.iter().step_by(step).take(1024).filter(|&&word| word != 0).count()
        }

        /// Fill 1024 pixels spread over the back buffer with a mark, once it
        /// is off screen.
        pub fn mark_back_buffer(&mut self) {
            self.wait_for_flip();
            let words = self.buffers[self.back].memory.words();
            let step = (words.len() / 1024).max(1);
            for word in words.iter_mut().step_by(step).take(1024) {
                *word = BUFFER_MARK;
            }
        }

        /// How many marked pixels the back buffer still has.
        pub fn marks_in_back_buffer(&mut self) -> usize {
            let words = self.buffers[self.back].memory.words();
            let step = (words.len() / 1024).max(1);
            words.iter().step_by(step).take(1024).filter(|&&word| word == BUFFER_MARK).count()
        }

        /// Up to 1024 pixels sampled from the back buffer, without those that
        /// still hold the mark of [`Self::mark_back_buffer`]. Call once the
        /// GPU has finished a frame that is held there.
        pub fn back_samples(&mut self) -> impl Iterator<Item = u32> + '_ {
            let words = self.buffers[self.back].memory.words();
            let step = (words.len() / 1024).max(1);
            words.iter().step_by(step).take(1024).copied().filter(|&word| word != BUFFER_MARK)
        }

        /// The command ring, to observe GPU progress.
        pub fn ring(&self) -> &Ring {
            &self.ring
        }

        /// Flip to the buffer of [`Self::begin_gpu_frame`] once the commands
        /// already in the ring have finished writing it.
        pub fn present_gpu_frame(&mut self) {
            self.ring.wait_for_pipeline();
            let back = &self.buffers[self.back];
            let address = back.memory.physical();
            let fetch_constant = back.fetch_constant;
            self.submit_flip(address, &fetch_constant);
            self.back ^= 1;
        }

        /// Submit the commands of [`Self::begin_gpu_frame`] without flipping
        /// to the buffer.
        pub fn hold_gpu_frame(&mut self) {
            self.ring.wait_for_pipeline();
            self.ring.kick();
        }

        /// Wait until the last submitted flip is latched by the display.
        /// The swap identifier can land before the display controller has
        /// taken the address write, so the address is also read back before
        /// the pending bit is trusted.
        fn wait_for_flip(&self) {
            let Some(flip) = self.pending else {
                return;
            };
            let mut spins = 0;
            while !flip.identifier.reached_by(self.ring.completed_identifier()) {
                relax(&mut spins);
            }
            let registers = GpuRegisters::get();
            // A display that never latches must not stop the title.
            let mut polls = 0;
            let mut wait = |spins: &mut u32| {
                relax(spins);
                polls += 1;
                polls < FLIP_POLL_LIMIT
            };
            let mut latched = true;
            while latched && registers.register(SCANOUT_ADDRESS).read() != flip.address.0 {
                latched = wait(&mut spins);
            }
            // A write during the blank that latched the flip takes effect at
            // once, so waiting out that blank keeps it to one flip per refresh.
            while latched && registers.register(SCANOUT_UPDATE).read() & (UPDATE_PENDING | UPDATE_TAKEN) != 0 {
                latched = wait(&mut spins);
            }
        }

        /// The scalers to use while the system shows a picture of its own, one
        /// for each size it may have. Without one for its size the picture is
        /// read as if it had the frames' size.
        pub fn set_system_scalers(&mut self, scalers: &'static [&'static Scaler]) {
            self.system_scalers = scalers;
        }

        /// The system's picture has been seen drawn, so it can be shown.
        pub fn trust_system_picture(&mut self) {
            self.hold = 0;
        }

        /// Set the scaler for the size of what is now shown, if it is not.
        fn rescale(&mut self, address: GpuAddress, shown: Option<SystemPicture>) {
            let Some(own) = self.scaler else {
                return;
            };
            let size = shown.map_or(own.front_buffer_size, |picture| picture.width << 16 | picture.height);
            if size == self.scaled {
                return;
            }
            let mut known = core::iter::once(own).chain(self.system_scalers.iter().copied());
            if let Some(scaler) = known.find(|scaler| scaler.front_buffer_size == size) {
                self.set_up_scaler(scaler, address);
                self.scaled = size;
            }
        }

        /// How many of the pixels sampled from the system's picture are
        /// black, and how many were sampled.
        pub fn black_in_system_picture(&mut self) -> (u32, u32) {
            let Some(picture) = self.system.filter(|picture| picture.writable) else {
                return (0, 0);
            };
            // SAFETY: the buffer the system handed over to be shown.
            unsafe { KeFlushCacheRange(picture.base, picture.words() * 4) };
            let black = (0..PICTURE_MARKS)
                .map(|at| picture.base + at * (picture.words() / PICTURE_MARKS) * 4)
                // SAFETY: inside that buffer.
                .map(|word| unsafe { (word as *const u32).read_volatile() })
                // Whichever end the alpha is at.
                .filter(|&pixel| pixel & 0x00ff_ffff == 0 || pixel & 0xffff_ff00 == 0)
                .count() as u32;
            (black, PICTURE_MARKS)
        }

        /// Mark pixels of the system's picture, to tell after the next flip
        /// whether the system drew it again. False when there is none.
        pub fn mark_system_picture(&mut self) -> bool {
            let Some(picture) = self.system.filter(|picture| picture.writable) else {
                return false;
            };
            self.wait_for_flip();
            for at in 0..PICTURE_MARKS {
                let word = picture.base + at * (picture.words() / PICTURE_MARKS) * 4;
                // SAFETY: inside the buffer the system handed over to be shown.
                unsafe { (word as *mut u32).write_volatile(BUFFER_MARK) };
            }
            // SAFETY: the same buffer.
            unsafe { KeFlushCacheRange(picture.base, picture.words() * 4) };
            true
        }

        /// How many of the marks the system's picture still has, once the
        /// graphics chip has finished what was sent to it.
        pub fn marks_in_system_picture(&mut self) -> u32 {
            let Some(picture) = self.system else {
                return 0;
            };
            self.wait_for_flip();
            self.ring.wait_for_pipeline();
            self.ring.kick();
            let mut spins = 0;
            let mut polls = 0;
            while !self.ring.pipeline_drained() && polls < FLIP_POLL_LIMIT {
                relax(&mut spins);
                polls += 1;
            }
            // SAFETY: the buffer the system handed over to be shown.
            unsafe { KeFlushCacheRange(picture.base, picture.words() * 4) };
            (0..PICTURE_MARKS)
                .map(|at| picture.base + at * (picture.words() / PICTURE_MARKS) * 4)
                // SAFETY: inside that buffer.
                .filter(|&word| unsafe { (word as *const u32).read_volatile() } == BUFFER_MARK)
                .count() as u32
        }

        /// What the last flip showed in place of its frame, if the system
        /// asked for something else.
        pub fn system_picture(&self) -> Option<SystemPicture> {
            self.system
        }

        /// Issue `VdSwap` and point the scanout at `address`, or at the
        /// system's picture when it hands one back.
        fn submit_flip(&mut self, address: GpuAddress, fetch_constant: &[u32; 6]) {
            let mut system_buffer = SystemCommandBuffer::new();
            let mut identifier = 0;
            // SAFETY: both outputs are writable.
            unsafe { VdGetSystemCommandBuffer(&mut system_buffer, &mut identifier) };

            let identifier_address = self.ring.identifier_address();
            let words = self.ring.reserve(SWAP_DWORDS + FLIP_DWORDS);
            let (swap, flip) = words.split_at_mut(SWAP_DWORDS as usize);
            // The console's library fills these in before the call and Xenia
            // reads them; the kernel overwrites them when the system command
            // buffer carries state of its own.
            let arguments = fetch::swap_arguments(fetch_constant);
            let mut outputs = arguments;
            let [out0, out1, out2, out3, out4] = &mut outputs;
            // SAFETY: `swap` has the 64 dwords VdSwap writes; the identifier
            // address is the writeback dword the ring registered.
            unsafe {
                VdSwap(
                    swap.as_mut_ptr(),
                    fetch_constant.as_ptr(),
                    identifier_address,
                    &system_buffer,
                    identifier,
                    out0,
                    out1,
                    out2,
                    out3,
                    out4,
                )
            };
            // As D3D: the outputs count only with system state, and in the
            // color space that was asked for.
            let [base, format, color_space, width, height] = outputs;
            let replaced = system_buffer.state != 0 && color_space == arguments[2] && base != arguments[0];
            let had_picture = self.system.is_some();
            self.system = replaced.then(|| SystemPicture {
                // SAFETY: translating an address reads no memory through it.
                address: unsafe { MmGetPhysicalAddress(base) },
                base,
                // SAFETY: a query, which reads no memory through the address.
                writable: unsafe { MmQueryAddressProtect(base) }.contains(PageProtection::READWRITE),
                format,
                width,
                height,
                own_scaling: system_buffer.has_scaling(),
            });
            // A picture handed over anew still holds what it last held, an
            // old menu among it, until the system's draw into it lands.
            if !had_picture {
                self.hold = match self.system {
                    Some(picture) if picture.writable => PICTURE_HOLD,
                    _ => 0,
                };
            }
            let shown = self.system.filter(|_| self.hold == 0);
            self.hold = self.hold.saturating_sub(1);
            let (address, format) = match shown {
                Some(picture) => (GpuAddress(picture.address), picture.format),
                None => (address, arguments[1]),
            };
            // After the swap's own commands, which draw the system's picture.
            let deep = format == FORMAT_2_10_10_10;
            flip[0] = type0(SCANOUT_ADDRESS, 1);
            flip[1] = address.0;
            flip[2] = type3(OPCODE_REGISTER_READ_MODIFY_WRITE, 3);
            flip[3] = u32::from(SCANOUT_CONTROL);
            flip[4] = SCANOUT_CONTROL_KEEP;
            flip[5] = if deep { SCANOUT_CONTROL_2_10_10_10 } else { 0 };
            flip[6] = type0(SCANOUT_FORMAT_1930, 1);
            flip[7] = if deep { 3 } else { 0 };
            if system_buffer.address != 0 {
                self.shader_epoch = ShaderEpoch::next();
            }
            self.ring.commit(FLIP_DWORDS + SWAP_DWORDS);
            // The first flip sets the scaler when it takes the screen over.
            if !self.first_flip {
                self.rescale(address, shown);
            }
            self.ring.kick();
            self.retrain_edram(Retraining::AfterSwap);
            self.pending = Some(Flip { identifier: SwapIdentifier(identifier), address });
            if self.first_flip {
                self.first_flip = false;
                self.take_over_screen(address);
            }
        }

        /// What D3D does after a title's first swap: set the video mode and
        /// the scaler, show the picture, and let go of the one an earlier
        /// title left on screen.
        fn take_over_screen(&mut self, address: GpuAddress) {
            // SAFETY: takes no pointers.
            unsafe { VdSetDisplayMode(DISPLAY_MODE_FLAGS) };
            let scaler_dwords = match self.scaler {
                Some(scaler) => self.set_up_scaler(scaler, address),
                None => 0,
            };
            self.load_identity_lut();
            let words = self.ring.reserve(4);
            words.copy_from_slice(&[type3(OPCODE_REGISTER_READ_MODIFY_WRITE, 3), SCREEN_BLANK, !1, 0]);
            self.ring.commit(4);
            self.ring.kick();
            let none = [0u32; 4];
            let mut previous = [0u32; 4];
            // SAFETY: both blocks are live and larger than the 12 bytes used.
            let kept = unsafe { VdPersistDisplay(none.as_ptr(), previous.as_mut_ptr()) };
            if kept != 0 && previous[0] != 0 {
                // SAFETY: the kernel hands the kept buffer to the caller, and
                // nothing shows it any more. D3D frees it from this region.
                unsafe { MmFreePhysicalMemory(MemoryRegion::Title, previous[0]) };
            }
            self.takeover = Some(Takeover { scaler_dwords, kept, previous });
        }

        /// Fill the lookup table so that colours reach the screen unchanged.
        /// A title that blanks the screen leaves it all black, and D3D loads
        /// it again when it next presents, so this does too.
        fn load_identity_lut(&mut self) {
            let words = self.ring.reserve(5);
            words.copy_from_slice(&[type0(LUT_MODE, 2), 0, 0, type0(LUT_WRITE_MASK, 1), 7]);
            self.ring.commit(5);
            for index in 0..256u32 {
                let level = (index << 2) | (index >> 6);
                let color = (level << 20) | (level << 10) | level;
                let words = self.ring.reserve(9);
                words.copy_from_slice(&[
                    type0(LUT_COLOR, 1),
                    color,
                    // D3D steps the index with a write that always happens.
                    type3(OPCODE_CONDITIONAL_WRITE, 6),
                    WRITE_ALWAYS,
                    u32::from(LUT_COLOR),
                    color,
                    u32::MAX,
                    u32::from(LUT_INDEX),
                    index + 1,
                ]);
                self.ring.commit(9);
            }
        }

        /// The packets of D3D's present when the scaler changes: the kernel's
        /// own between a lock and an unlock of the display registers, with
        /// the surface to show.
        fn set_up_scaler(&mut self, scaler: &Scaler, address: GpuAddress) -> u32 {
            // Type-2 packets, which do nothing, where the kernel leaves off.
            let mut commands = [0x8000_0000u32; SCALER_DWORDS];
            // SAFETY: each pointer is to a live array of the size the kernel
            // reads or, for `commands`, the capacity passed.
            let written = unsafe {
                VdInitializeScalerCommandBuffer(
                    scaler.source_origin,
                    scaler.source_size,
                    scaler.destination_origin,
                    scaler.destination_size,
                    scaler.front_buffer_size,
                    scaler.vertical_filter,
                    scaler.vertical.as_ptr(),
                    scaler.horizontal_filter,
                    scaler.horizontal.as_ptr(),
                    scaler.parameters.as_ptr(),
                    commands.as_mut_ptr(),
                    SCALER_DWORDS as u32,
                )
            };
            let count = (written as usize).min(SCALER_DWORDS);
            let idle = [type3(OPCODE_WAIT, 5), WAIT_REGISTER_EQUAL, u32::from(SCALER_UPDATE), 0, 1, 0x100];
            let lock = [
                [type0(SCALER_UPDATE, 1), SCALER_LOCKED],
                [type0(SCALER_ENABLE, 1), 1],
                [type0(SCALER_UPDATE, 1), 0],
            ];
            let words = self.ring.reserve(16);
            words[..6].copy_from_slice(lock.as_flattened());
            words[6..12].copy_from_slice(&idle);
            words[12..].copy_from_slice(&[type0(FLIP_CONTROL, 1), 0, type0(SURFACE_UPDATE_LOCK, 1), 1]);
            self.ring.commit(16);
            if count != 0 {
                self.ring.reserve(count as u32).copy_from_slice(&commands[..count]);
                self.ring.commit(count as u32);
            }
            let words = self.ring.reserve(18);
            words[..8].copy_from_slice(&[
                type3(OPCODE_REGISTER_READ_MODIFY_WRITE, 3),
                u32::from(SCANOUT_CONTROL),
                SCANOUT_CONTROL_KEEP,
                0,
                type0(SCANOUT_FORMAT_1930, 1),
                0,
                type0(SCANOUT_ADDRESS, 1),
                address.0,
            ]);
            words[8..10].copy_from_slice(&[type0(SURFACE_UPDATE_LOCK, 1), 0]);
            words[10..16].copy_from_slice(&idle);
            // D3D leaves 1 here, so that an address takes effect at the next
            // line, and times its flips to the blank itself. This crate needs
            // the controller to hold an address back until the blank.
            words[16..].copy_from_slice(&[type0(FLIP_CONTROL, 1), 0]);
            self.ring.commit(18);
            self.ring.kick();
            written
        }

        /// Wait for the GPU to finish the last frame, then give the display
        /// its address from the processor, as D3D does on each present. The
        /// write the frame's own commands make is left in place.
        pub fn finish_flip(&mut self) {
            let Some(flip) = self.pending.as_ref() else {
                return;
            };
            let address = flip.address.0;
            let mut spins = 0;
            let mut polls = 0;
            // A GPU that has stopped must not stop the processor too.
            while !self.ring.pipeline_drained() && polls < FLIP_POLL_LIMIT {
                relax(&mut spins);
                polls += 1;
            }
            // SAFETY: the address is a whole front buffer, written by now.
            unsafe { GpuRegisters::get().register(SCANOUT_ADDRESS).write(address) };
        }

        /// What taking over the screen reported, after the first flip.
        pub fn takeover(&self) -> Option<Takeover> {
            self.takeover
        }
    }

    /// A value no frame of the dashboard holds.
    const BUFFER_MARK: u32 = 0x1234_5678;

    /// Polls of the display before a flip is taken as done: about 100 ms.
    const FLIP_POLL_LIMIT: u32 = SPINS_BEFORE_SLEEP + 100;

    /// Polls before a wait starts to sleep: enough for a wait that is about
    /// to end.
    const SPINS_BEFORE_SLEEP: u32 = 64;

    /// One step of a wait on the GPU or the display. A long wait, such as the
    /// one for the vertical blank, sleeps a millisecond at a time, so that the
    /// processor does not heat the console by spinning.
    pub(crate) fn relax(spins: &mut u32) {
        if *spins < SPINS_BEFORE_SLEEP {
            *spins += 1;
            processor::low_priority_hint();
            return;
        }
        // Negative is relative, in units of 100 ns.
        let millisecond: i64 = -10_000;
        // SAFETY: the interval is a live local; the wait is not alertable, so
        // no callback runs on this thread.
        let _ = unsafe { KeDelayExecutionThread(ProcessorMode::Kernel, false, &millisecond) };
    }

    impl Drop for Display {
        fn drop(&mut self) {
            self.wait_for_flip();
            // Leave the scanout as the kernel's own ring does with no title:
            // address 0, so it never reads freed memory.
            let shown = self.buffers[self.back ^ 1].fetch_constant;
            self.submit_flip(GpuAddress(0), &shown);
            self.wait_for_flip();
            self.ring.detach();
            release_engines();
        }
    }

    fn release_engines() {
        if ENGINES_OWNED.swap(false, Ordering::AcqRel) {
            // SAFETY: the engines are owned by this title and idle.
            unsafe { VdShutdownEngines() };
        }
    }
}
