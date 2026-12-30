//! Unpacks the image inside an XEX2 file, for reading what a homebrew program
//! says of itself without loading it.
//!
//! Only files sealed with a development kit's key, which is all zeros, and
//! files that are not encrypted: no retail key is here. The image is not
//! checked against the hashes in the file.

use core::fmt;

use aes::Aes128;
use aes::cipher::{Array, BlockCipherDecrypt, KeyInit};

/// The optional header that says how the image is stored.
const FILE_FORMAT: u32 = 0x0000_03FF;
/// Where the wrapped file key is in the security info.
const FILE_KEY: usize = 0x150;
/// What every LZX frame but the last expands to.
const FRAME: usize = 0x8000;
/// A block of the compressed data starts with the next one's size and hash.
const BLOCK_HEADER: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Not an XEX2 file.
    NotXex,
    /// The file ends before what it says it holds, or contradicts itself.
    Malformed,
    /// Stored in a way this does not read, such as a patch.
    Unsupported,
    /// The image is larger than was allowed for.
    TooLarge,
    /// The data would not decompress, as when its key is not the
    /// development kit's.
    Compressed,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotXex => "not an XEX2 file",
            Self::Malformed => "the file is damaged",
            Self::Unsupported => "the file is stored in a way that is not read",
            Self::TooLarge => "the image is too large",
            Self::Compressed => "the file would not decompress",
        })
    }
}

impl std::error::Error for Error {}

fn bytes(data: &[u8], at: usize, length: usize) -> Result<&[u8], Error> {
    at.checked_add(length).and_then(|end| data.get(at..end)).ok_or(Error::Malformed)
}

fn u16_at(data: &[u8], at: usize) -> Result<u16, Error> {
    Ok(u16::from_be_bytes(bytes(data, at, 2)?.try_into().map_err(|_| Error::Malformed)?))
}

fn u32_at(data: &[u8], at: usize) -> Result<u32, Error> {
    Ok(u32::from_be_bytes(bytes(data, at, 4)?.try_into().map_err(|_| Error::Malformed)?))
}

/// AES-128-CBC from a zero vector, over the whole 16-byte blocks.
fn decrypt(key: [u8; 16], data: &mut [u8]) {
    let cipher = Aes128::new(&Array::from(key));
    let mut chain = [0u8; 16];
    for block in data.as_chunks_mut::<16>().0 {
        let sealed = *block;
        let mut plain = Array::from(sealed);
        cipher.decrypt_block(&mut plain);
        for ((byte, plain), chain) in block.iter_mut().zip(plain).zip(chain) {
            *byte = plain ^ chain;
        }
        chain = sealed;
    }
}

/// The image of the XEX in `file`, of `limit` bytes at the most.
pub fn unpack(file: &[u8], limit: usize) -> Result<Vec<u8>, Error> {
    if !file.starts_with(b"XEX2") {
        return Err(Error::NotXex);
    }
    let data_at = u32_at(file, 8)? as usize;
    let security = u32_at(file, 0x10)? as usize;
    let headers = u32_at(file, 0x14)? as usize;
    let format = (0..headers.min(file.len() / 8))
        .map(|n| 0x18 + n * 8)
        .find(|&at| u32_at(file, at) == Ok(FILE_FORMAT))
        .ok_or(Error::Malformed)?;
    let format = u32_at(file, format + 4)? as usize;
    let (size, encryption, compression) = (u32_at(file, format)? as usize, u16_at(file, format + 4)?, u16_at(file, format + 6)?);
    let length = u32_at(file, security.saturating_add(4))? as usize;
    if length > limit {
        return Err(Error::TooLarge);
    }

    let mut data = file.get(data_at..).ok_or(Error::Malformed)?.to_vec();
    match encryption {
        0 => {}
        1 => {
            // The file's key, unwrapped with the development kit's: one block
            // from a zero vector.
            let mut key = [0u8; 16];
            key.copy_from_slice(bytes(file, security.saturating_add(FILE_KEY), 16)?);
            decrypt([0; 16], &mut key);
            decrypt(key, &mut data);
        }
        _ => return Err(Error::Unsupported),
    }

    let mut image = vec![0u8; length];
    match compression {
        0 => {
            let held = data.len().min(length);
            image[..held].copy_from_slice(&data[..held]);
        }
        // Runs of data, each followed by so many zeros.
        1 => {
            let (mut from, mut to) = (0usize, 0usize);
            for run in (format + 8..format.saturating_add(size)).step_by(8) {
                let (held, zeros) = (u32_at(file, run)? as usize, u32_at(file, run + 4)? as usize);
                let part = bytes(&data, from, held)?;
                let place = to.checked_add(held).and_then(|end| image.get_mut(to..end)).ok_or(Error::Malformed)?;
                place.copy_from_slice(part);
                from += held;
                to = to.saturating_add(held).saturating_add(zeros);
            }
        }
        2 => expand(&data, u32_at(file, format + 8)? as usize, u32_at(file, format + 12)? as usize, &mut image)?,
        _ => return Err(Error::Unsupported),
    }
    Ok(image)
}

/// A chain of blocks, the first `block` bytes long, each holding LZX frames
/// behind their 16-bit sizes.
fn expand(data: &[u8], window: usize, mut block: usize, image: &mut [u8]) -> Result<(), Error> {
    // The decoder refuses any other size, after it has been made.
    if !window.is_power_of_two() || window > 1 << 21 {
        return Err(Error::Malformed);
    }
    let mut decoder = xenon_lzx::Decoder::new(vec![0u8; window], FRAME).map_err(|_| Error::Malformed)?;
    let (mut from, mut to) = (0usize, 0usize);
    while block > 0 && to < image.len() {
        if block < BLOCK_HEADER {
            return Err(Error::Compressed);
        }
        let held = bytes(data, from, block).map_err(|_| Error::Compressed)?;
        let next = u32_at(held, 0)? as usize;
        let mut at = BLOCK_HEADER;
        while let Ok(frame) = u16_at(held, at) {
            if frame == 0 || to >= image.len() {
                break;
            }
            let frame = bytes(held, at + 2, usize::from(frame)).map_err(|_| Error::Compressed)?;
            let end = image.len().min(to + FRAME);
            decoder.decompress(frame, &mut image[to..end]).map_err(|_| Error::Compressed)?;
            to = end;
            at += 2 + frame.len();
        }
        from += block;
        block = next;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use aes::cipher::BlockCipherEncrypt;

    use super::*;

    fn encrypt(key: [u8; 16], data: &mut [u8]) {
        let cipher = Aes128::new(&Array::from(key));
        let mut chain = [0u8; 16];
        for block in data.as_chunks_mut::<16>().0 {
            let mut mixed = Array::from(core::array::from_fn::<u8, 16, _>(|n| block[n] ^ chain[n]));
            cipher.encrypt_block(&mut mixed);
            block.copy_from_slice(&mixed);
            chain.copy_from_slice(&mixed);
        }
    }

    /// An XEX of two runs: 32 bytes and 16 zeros, then 16 bytes.
    fn file(encrypted: bool) -> Vec<u8> {
        let put = |file: &mut Vec<u8>, at: usize, value: u32| file[at..at + 4].copy_from_slice(&value.to_be_bytes());
        let mut file = vec![0u8; 0x300];
        file[..4].copy_from_slice(b"XEX2");
        for (at, value) in [(8, 0x300), (0x10, 0x100), (0x14, 1), (0x18, FILE_FORMAT), (0x1C, 0x40), (0x104, 64)] {
            put(&mut file, at, value);
        }
        put(&mut file, 0x40, 24);
        file[0x47] = 1;
        for (at, value) in [(0x48, 32), (0x4C, 16), (0x50, 16), (0x54, 0)] {
            put(&mut file, at, value);
        }
        let mut data: Vec<u8> = (1..=48).collect();
        if encrypted {
            file[0x45] = 1;
            let session = [7u8; 16];
            let mut wrapped = session;
            encrypt([0; 16], &mut wrapped);
            file[0x100 + FILE_KEY..0x100 + FILE_KEY + 16].copy_from_slice(&wrapped);
            encrypt(session, &mut data);
        }
        file.extend(data);
        file
    }

    fn image() -> Vec<u8> {
        (1..=32).chain([0; 16]).chain(33..=48).collect()
    }

    #[test]
    fn runs_and_their_zeros_are_laid_out() {
        assert_eq!(unpack(&file(false), 1024), Ok(image()));
    }

    #[test]
    fn a_development_kits_file_is_unsealed() {
        assert_eq!(unpack(&file(true), 1024), Ok(image()));
    }

    #[test]
    fn what_is_wrong_with_a_file_is_said() {
        assert_eq!(unpack(b"MZ", 1024), Err(Error::NotXex));
        assert_eq!(unpack(&file(false), 8), Err(Error::TooLarge));
        assert_eq!(unpack(&file(false)[..0x110], 1024), Err(Error::Malformed));
    }
}
