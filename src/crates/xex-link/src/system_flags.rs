//! The system flags header, which the XEX builder has no setting for: the
//! entry is put into the built file, which is then signed again.

use xex2::Xex2;
use xex2::opt::SystemFlags;
use xex2::writer::RemoveLimits;

const KEY: u32 = 0x0003_0000;
/// Fields of the main header.
const DATA_OFFSET: usize = 0x08;
const SECURITY_OFFSET: usize = 0x10;
const ENTRY_COUNT: usize = 0x14;
/// The optional header index: a key and a value each.
const ENTRIES: usize = 0x18;
const ENTRY: usize = 8;
/// Where the security info counts its page descriptors, and they start.
const DESCRIPTOR_COUNT: usize = 0x180;
const DESCRIPTORS: usize = 0x184;
const DESCRIPTOR: usize = 24;

/// `xex`, which has no system flags header, with one holding `flags`.
pub fn add(xex: &[u8], flags: SystemFlags) -> Result<Vec<u8>, String> {
    let word = |bytes: &[u8], at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let put = |bytes: &mut [u8], at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());

    let data = word(xex, DATA_OFFSET) as usize;
    let security = word(xex, SECURITY_OFFSET) as usize;
    let count = word(xex, ENTRY_COUNT) as usize;
    let end = security + DESCRIPTORS + word(xex, security + DESCRIPTOR_COUNT) as usize * DESCRIPTOR;
    if end + ENTRY > data {
        return Err("no room in the header for the system flags".to_string());
    }

    // The kernel searches the index by key, so it stays in order.
    let place = (0..count).find(|i| word(xex, ENTRIES + i * ENTRY) > KEY).unwrap_or(count);
    let at = ENTRIES + place * ENTRY;
    let mut out = xex.to_vec();
    out.copy_within(at..end, at + ENTRY);
    put(&mut out, at, KEY);
    put(&mut out, at + 4, flags.bits());

    // Everything behind the index moved up by one entry. A key whose low byte
    // is above 1 has the offset of its data as its value.
    for i in 0..=count {
        let entry = ENTRIES + i * ENTRY;
        if word(&out, entry) & 0xff > 1 {
            let offset = word(&out, entry + 4) + ENTRY as u32;
            put(&mut out, entry + 4, offset);
        }
    }
    put(&mut out, SECURITY_OFFSET, (security + ENTRY) as u32);
    put(&mut out, ENTRY_COUNT, count as u32 + 1);

    // With no limit to remove, this rewrites the header hash and signature.
    let describe = |error| format!("{error:?}");
    let signed = Xex2::parse(&out).map_err(describe)?.modify(&out, &RemoveLimits::default()).map_err(describe)?;
    let checked = Xex2::parse(&signed).map_err(describe)?;
    xex2::hashes::verify_headers(&signed, &checked).map_err(describe)?;
    Ok(signed)
}
