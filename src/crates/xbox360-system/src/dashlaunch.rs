//! DashLaunch runtime state and options.

use core::ffi::CStr;
use core::ffi::c_char;
use core::num::NonZeroU32;

use xbox360_status::NtStatus;

use crate::console::kernel_version;
use crate::module::Ordinal;
use crate::module::module_handle;
use crate::module::resolve_export;

mod offset {
    pub const ID: u32 = 0x00;
    pub const TARGET_KERNEL: u32 = 0x214;
    pub const DEBUG_ROUTINE: u32 = 0x21c;
    pub const DEBUG_STEP_PATCH: u32 = 0x220;
}

const LAUNCH_DATA_ID: u32 = u32::from_be_bytes(*b"DL30");
const LAUNCH_DATA: Ordinal = match Ordinal::new(1) {
    Some(ordinal) => ordinal,
    None => panic!("ordinal 0"),
};

/// Validated `launch.xex` export 1 data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchData(NonZeroU32);

impl LaunchData {
    /// Resolve the data for the running kernel.
    pub fn current() -> Option<Self> {
        // SAFETY: DashLaunch keeps launch.xex loaded while a plugin runs.
        let module = unsafe { module_handle(c"launch.xex") }.ok()?;
        let address = NonZeroU32::new(resolve_export(module, LAUNCH_DATA).ok()?.raw())?;
        let data = Self(address);

        (data.read_u32(offset::ID) == LAUNCH_DATA_ID
            && data.read_u16(offset::TARGET_KERNEL) == kernel_version().build)
            .then_some(data)
    }

    /// Address of the kernel `KiDebugRoutine` pointer resolved by DashLaunch.
    pub fn debug_routine_variable(self) -> Option<NonZeroU32> {
        NonZeroU32::new(self.read_u32(offset::DEBUG_ROUTINE))
    }

    /// Address of the instruction DashLaunch identifies for enabling single-step exceptions.
    pub fn single_step_patch(self) -> Option<NonZeroU32> {
        NonZeroU32::new(self.read_u32(offset::DEBUG_STEP_PATCH))
    }

    fn read_u32(self, offset: u32) -> u32 {
        let address = self.0.get() + offset;
        // SAFETY: fields of launch data stay mapped and have their natural alignment.
        unsafe { core::ptr::with_exposed_provenance::<u32>(address as usize).read_volatile() }
    }

    fn read_u16(self, offset: u32) -> u16 {
        let address = self.0.get() + offset;
        // SAFETY: fields of launch data stay mapped and have their natural alignment.
        unsafe { core::ptr::with_exposed_provenance::<u16>(address as usize).read_volatile() }
    }
}

/// `launch.xex` export 2, `NTSTATUS dlaunchStartSysModule(char *path)`.
const START_SYSTEM_MODULE: Ordinal = match Ordinal::new(2) {
    Some(ordinal) => ordinal,
    None => panic!("ordinal 0"),
};
/// Room for a path handed to DashLaunch, its NUL included.
const PATH_ROOM: usize = 260;

/// Loads the DLL at `path` as a system module, which stays loaded when the
/// title ends: the kernel refuses a title that asks this itself. `path` is a
/// device path such as `\Device\Harddisk0\Partition1\plugin.xex`, as drive
/// letters are each title's own. Gives the loader's status, or `None` when
/// DashLaunch is not running or `path` is too long.
pub fn start_system_module(path: &CStr) -> Option<NtStatus> {
    LaunchData::current()?;
    // SAFETY: DashLaunch keeps launch.xex loaded while a plugin runs.
    let module = unsafe { module_handle(c"launch.xex") }.ok()?;
    let address = resolve_export(module, START_SYSTEM_MODULE).ok()?;
    // SAFETY: this ordinal of a DashLaunch 3 launch.xex, checked for above, is
    // a function of this signature.
    let start = unsafe { core::mem::transmute::<*const (), unsafe extern "C" fn(*mut c_char) -> u32>(address.as_ptr()) };
    // The export takes its path as writable, so it is given a copy.
    let mut copy = [0u8; PATH_ROOM];
    copy.get_mut(..path.to_bytes_with_nul().len())?.copy_from_slice(path.to_bytes_with_nul());
    // SAFETY: the copy is NUL-terminated and live for the call.
    Some(NtStatus(unsafe { start(copy.as_mut_ptr().cast()) }))
}

/// `launch.xex` export 9, `BOOL dlaunchGetOptValByName(char *name, DWORD *value)`.
const GET_OPTION: Ordinal = match Ordinal::new(9) {
    Some(ordinal) => ordinal,
    None => panic!("ordinal 0"),
};
/// Export 10, `BOOL dlaunchSetOptValByName(char *name, DWORD *value)`.
const SET_OPTION: Ordinal = match Ordinal::new(10) {
    Some(ordinal) => ordinal,
    None => panic!("ordinal 0"),
};

type OptionFn = unsafe extern "C" fn(*const c_char, *mut u32) -> u32;

/// DashLaunch's options, by the names `launch.ini` gives them. Its option
/// numbers change between releases, so they are not used.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    get: OptionFn,
    set: OptionFn,
}

impl Options {
    /// `None` when DashLaunch is not running, or is not of this kernel.
    pub fn current() -> Option<Self> {
        LaunchData::current()?;
        // SAFETY: DashLaunch keeps launch.xex loaded while a plugin runs.
        let module = unsafe { module_handle(c"launch.xex") }.ok()?;
        let export = |ordinal| {
            let address = resolve_export(module, ordinal).ok()?;
            // SAFETY: these ordinals of a DashLaunch 3 launch.xex, checked for
            // above, are functions of this signature.
            Some(unsafe { core::mem::transmute::<*const (), OptionFn>(address.as_ptr()) })
        };
        Some(Self { get: export(GET_OPTION)?, set: export(SET_OPTION)? })
    }

    /// The value of the option `name`, `None` if there is no such option.
    pub fn get(self, name: &CStr) -> Option<u32> {
        let mut value = 0;
        // SAFETY: `name` is NUL-terminated and `value` is live local storage.
        let found = unsafe { (self.get)(name.as_ptr(), &mut value) };
        (found != 0).then_some(value)
    }

    /// Sets the option `name` until the console restarts, and says whether it
    /// was taken. `launch.ini` is left as it is.
    pub fn set(self, name: &CStr, mut value: u32) -> bool {
        // SAFETY: as in `get`.
        unsafe { (self.set)(name.as_ptr(), &mut value) != 0 }
    }
}
