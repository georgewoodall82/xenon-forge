//! Reading and writing a volume's device itself, sector by sector, past any
//! file system on it (`NtOpenFile`, `NtReadFile`, `NtWriteFile`).
//!
//! What is written here replaces whatever the volume held, so a caller should
//! be sure of what it is writing over.
//!
//! ```ignore
//! let volume = RawVolume::open(br"\Device\Harddisk0\SystemPartition")?;
//! let mut first = [0; 0x200];
//! volume.read_at(0, &mut first)?;
//! ```

use xbox360_status::KernelError;
use xbox360_sys::xboxkrnl;
use xbox360_sys::xboxkrnl::AccessMask;
use xbox360_sys::xboxkrnl::AnsiString;
use xbox360_sys::xboxkrnl::CreateOptions;
use xbox360_sys::xboxkrnl::Handle;
use xbox360_sys::xboxkrnl::IoStatusBlock;
use xbox360_sys::xboxkrnl::ObjectAttributeFlags;
use xbox360_sys::xboxkrnl::ObjectAttributes;
use xbox360_sys::xboxkrnl::ShareAccess;

/// The unit a device is read and written in: offsets and lengths are whole
/// numbers of it.
pub const SECTOR: usize = 0x200;

/// An open volume device, closed on drop.
pub struct RawVolume {
    handle: Handle,
}

impl RawVolume {
    /// Opens the device at the object path `path`, to read and write.
    ///
    /// # Errors
    ///
    /// The status of `NtOpenFile`. [`KernelError::InvalidParameter`] when
    /// `path` is longer than an object name can be.
    pub fn open(path: &[u8]) -> Result<Self, KernelError> {
        let name = AnsiString::new(path).ok_or(KernelError::InvalidParameter)?;
        let attributes = ObjectAttributes {
            root_directory: Handle::NULL,
            object_name: &name,
            attributes: ObjectAttributeFlags::CASE_INSENSITIVE,
        };
        let mut io_status = IoStatusBlock::default();
        let mut handle = Handle::NULL;

        // SAFETY: `attributes`, `name` and `path` live through the call, which
        // writes the live locals `handle` and `io_status`.
        let status = unsafe {
            xboxkrnl::NtOpenFile(
                &mut handle,
                AccessMask::READ_DATA | AccessMask::WRITE_DATA | AccessMask::SYNCHRONIZE,
                &attributes,
                &mut io_status,
                ShareAccess::READ | ShareAccess::WRITE,
                CreateOptions::SYNCHRONOUS_IO_NONALERT,
            )
        };
        status.result()?;

        Ok(Self { handle })
    }

    /// Fills `into` from byte `offset`. Both its length and `offset` are whole
    /// sectors.
    ///
    /// # Errors
    ///
    /// The status of `NtReadFile`, which is how reading past the end of the
    /// volume shows. [`KernelError::InvalidParameter`] for what is not whole
    /// sectors, or when less than all of it came.
    pub fn read_at(&self, offset: u64, into: &mut [u8]) -> Result<(), KernelError> {
        whole(offset, into.len())?;
        let mut aligned = Sector([0; SECTOR]);
        for (at, sector) in (offset..).step_by(SECTOR).zip(into.chunks_exact_mut(SECTOR)) {
            let mut io_status = IoStatusBlock::default();
            // SAFETY: the handle is open for synchronous I/O, so the read
            // completes before the call returns, writing at most a sector to
            // `aligned` and the live local `io_status`.
            let status = unsafe {
                xboxkrnl::NtReadFile(
                    self.handle,
                    Handle::NULL,
                    0,
                    0,
                    &mut io_status,
                    aligned.0.as_mut_ptr(),
                    SECTOR as u32,
                    &at,
                )
            };
            status.result()?;
            all(io_status.information)?;
            sector.copy_from_slice(&aligned.0);
        }
        Ok(())
    }

    /// Writes `from` at byte `offset`. Both its length and `offset` are whole
    /// sectors.
    ///
    /// # Errors
    ///
    /// As for [`read_at`](Self::read_at), from `NtWriteFile`.
    pub fn write_at(&self, offset: u64, from: &[u8]) -> Result<(), KernelError> {
        whole(offset, from.len())?;
        let mut aligned = Sector([0; SECTOR]);
        for (at, sector) in (offset..).step_by(SECTOR).zip(from.chunks_exact(SECTOR)) {
            aligned.0.copy_from_slice(sector);
            let mut io_status = IoStatusBlock::default();
            // SAFETY: as in `read_at`, the write reading a sector of `aligned`.
            let status = unsafe {
                xboxkrnl::NtWriteFile(
                    self.handle,
                    Handle::NULL,
                    0,
                    0,
                    &mut io_status,
                    aligned.0.as_ptr(),
                    SECTOR as u32,
                    &at,
                )
            };
            status.result()?;
            all(io_status.information)?;
        }
        Ok(())
    }
}

/// A sector's worth of memory, aligned as a disk's driver may want it.
#[repr(C, align(16))]
struct Sector([u8; SECTOR]);

impl Drop for RawVolume {
    fn drop(&mut self) {
        // SAFETY: `handle` is open and not used after this.
        unsafe { xboxkrnl::NtClose(self.handle) };
    }
}

fn whole(offset: u64, length: usize) -> Result<(), KernelError> {
    if offset % SECTOR as u64 == 0 && length % SECTOR == 0 {
        Ok(())
    } else {
        Err(KernelError::InvalidParameter)
    }
}

fn all(done: u32) -> Result<(), KernelError> {
    if done as usize == SECTOR {
        Ok(())
    } else {
        Err(KernelError::InvalidParameter)
    }
}
