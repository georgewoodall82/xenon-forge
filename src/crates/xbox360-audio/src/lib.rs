//! Short sounds through the kernel's render driver. [`Output`] takes its
//! sounds up front, and [`Output::play`] starts one of them: the kernel asks
//! for the next 5.33 ms of sound on a thread of its own, which mixes whatever
//! is playing there.

#![no_std]
// Other targets build the mixer and its tests only.
#![cfg_attr(not(target_os = "xbox360"), allow(dead_code))]

extern crate alloc;
#[cfg(test)]
extern crate std;

mod mix;
#[cfg(target_os = "xbox360")]
mod output;

pub use mix::CHANNELS;
pub use mix::Clip;
pub use mix::FRAME_FLOATS;
pub use mix::FRAME_SAMPLES;
pub use mix::Mixer;
pub use mix::Requests;
pub use mix::SAMPLE_RATE;
#[cfg(target_os = "xbox360")]
pub use output::Error;
#[cfg(target_os = "xbox360")]
pub use output::Output;
