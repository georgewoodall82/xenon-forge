//! Xbox disc images on the console: finding the game's partition in one as it
//! streams past, reading what is on it, and turning it into a Games on Demand
//! package the dashboard can start.
//!
//! An image is eight gigabytes or so, so it is taken in the order it comes,
//! from a zip or the network: [`Locator`] passes on the game partition to any
//! writer, [`PackageWriter`] being the one that makes a package of it. What
//! can only be known from the middle of the disc (its title id, how much of it
//! is used) is read back from what was written.
//!
//! The formats and the conversion are those of iso2god-next
//! (<https://github.com/georgewoodall82/iso2god-next>, itself a fork of
//! iso2god-rs), from which much of this is taken: see `LICENSE`.
//!
//! Copyright (c) 2023 Ilia Pozdnyakov
//! Copyright (c) 2026 George Woodall

pub mod disc;
pub mod package;

pub use disc::{Disc, DiscFile, Execution, Locator};
pub use package::{Header, Package, PackageWriter};

use std::io;

/// The size of the blocks a package is hashed in.
pub const BLOCK: u64 = 0x1000;

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

#[cfg(test)]
pub(crate) mod test_image;
