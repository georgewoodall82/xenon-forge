//! The kernel's render driver. It calls back on a thread of its own every
//! 5.33 ms for the next frame.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::alloc::Allocator;
use core::alloc::Layout;
use core::cell::UnsafeCell;
use core::ptr::NonNull;
use core::sync::atomic::AtomicBool;
use core::sync::atomic::AtomicU32;
use core::sync::atomic::Ordering;
use core::time::Duration;

use xbox360_sys::xboxkrnl::MemoryRegion;
use xbox360_sys::xboxkrnl::PageProtection;
use xbox360_sys::xboxkrnl::XAudioRegisterRenderDriverClient;
use xbox360_sys::xboxkrnl::XAudioSubmitRenderDriverFrame;
use xbox360_sys::xboxkrnl::XAudioUnregisterRenderDriverClient;
use xbox360_system::physical_memory::PhysicalAllocator;

use crate::Clip;
use crate::FRAME_FLOATS;
use crate::Mixer;
use crate::Requests;

/// Frames written in turn: the driver may still hold the one submitted last.
const FRAMES: usize = 4;
/// Longer than a call back takes and the time between two.
const SETTLE: Duration = Duration::from_millis(20);

#[derive(Debug)]
pub enum Error {
    /// There was no physical memory for the frames.
    Memory,
    /// The kernel refused the client, with this status.
    Register(u32),
}

/// What the driver's thread works with. It is never freed: a call back can
/// still be on its way when the client has been removed.
struct Shared {
    requests: Requests,
    /// The kernel's handle for the client, 0 until it is known and once it
    /// has been removed.
    driver: AtomicU32,
    stopping: AtomicBool,
    frames: NonNull<[[f32; FRAME_FLOATS]; FRAMES]>,
    /// These two belong to the driver's thread.
    next: UnsafeCell<usize>,
    mixer: UnsafeCell<Mixer>,
}

/// Sounds playing through the render driver. Drop it before another title is
/// started.
pub struct Output {
    shared: &'static Shared,
}

extern "C" fn render(context: *const u32) {
    // SAFETY: the kernel passes the address of the word given at
    // registration, which is that of the leaked `Shared`.
    let shared = unsafe { &*(context.read() as usize as *const Shared) };
    if shared.stopping.load(Ordering::Acquire) {
        return;
    }
    // The first call can beat the handle into memory.
    let mut driver = shared.driver.load(Ordering::Acquire);
    for _ in 0..100_000 {
        if driver != 0 {
            break;
        }
        core::hint::spin_loop();
        driver = shared.driver.load(Ordering::Acquire);
    }
    if driver == 0 {
        return;
    }
    // SAFETY: the kernel makes these calls one at a time on one thread, and
    // nothing else touches the mixer, the index or the frames.
    let (mixer, next, frames) = unsafe { (&mut *shared.mixer.get(), &mut *shared.next.get(), &mut *shared.frames.as_ptr()) };
    while let Some(clip) = shared.requests.pop() {
        mixer.play(clip);
    }
    let frame = &mut frames[*next];
    *next = (*next + 1) % FRAMES;
    mixer.fill(frame);
    // SAFETY: the frame is 6 channels of 256 floats and stays untouched
    // until three more have been submitted.
    unsafe { XAudioSubmitRenderDriverFrame(driver, frame.as_ptr() as u32) };
}

xbox360_sys::bridged!(render_entry, render);

impl Output {
    /// Registers with the driver. `clips` are what [`play`](Self::play) can
    /// start, by their places in the list.
    pub fn new(clips: Vec<Clip>) -> Result<Self, Error> {
        let memory = PhysicalAllocator::new(MemoryRegion::Title, PageProtection::READWRITE);
        let layout = Layout::new::<[[f32; FRAME_FLOATS]; FRAMES]>().align_to(0x1000).map_err(|_| Error::Memory)?;
        let frames = memory.allocate_zeroed(layout).map_err(|_| Error::Memory)?;
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            requests: Requests::default(),
            driver: AtomicU32::new(0),
            stopping: AtomicBool::new(false),
            frames: frames.cast(),
            next: UnsafeCell::new(0),
            mixer: UnsafeCell::new(Mixer::new(clips)),
        }));
        let client = [render_entry as *const () as u32, core::ptr::from_ref(shared) as u32];
        // SAFETY: `client` is the entry and its context, both of which last
        // as long as the program, and the handle has a word to go to.
        let status = unsafe { XAudioRegisterRenderDriverClient(client.as_ptr(), shared.driver.as_ptr()) };
        if status != 0 {
            return Err(Error::Register(status));
        }
        Ok(Self { shared })
    }

    /// Starts a sound.
    pub fn play(&mut self, clip: usize) {
        self.shared.requests.push(clip);
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        self.shared.stopping.store(true, Ordering::Release);
        let driver = self.shared.driver.swap(0, Ordering::AcqRel);
        // SAFETY: `new` registered this client, once.
        unsafe { XAudioUnregisterRenderDriverClient(driver) };
        xbox360_time::sleep(SETTLE);
    }
}
