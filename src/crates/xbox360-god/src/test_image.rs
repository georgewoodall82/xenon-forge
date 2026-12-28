//! A small pretend game disc for tests.

const SECTOR: usize = 0x800;
pub const TITLE: u32 = 0x4d53_07e6;
pub const MEDIA: u32 = 0x1234_abcd;

pub fn contents(length: usize) -> Vec<u8> {
    (0..length as u32).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect()
}

fn entry(table: &mut [u8], at: usize, links: (u16, u16), sector: u32, size: u32, attributes: u8, name: &str) {
    table[at..at + 2].copy_from_slice(&links.0.to_le_bytes());
    table[at + 2..at + 4].copy_from_slice(&links.1.to_le_bytes());
    table[at + 4..at + 8].copy_from_slice(&sector.to_le_bytes());
    table[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
    table[at + 12] = attributes;
    table[at + 13] = name.len() as u8;
    table[at + 14..at + 14 + name.len()].copy_from_slice(name.as_bytes());
}

/// A partition with `default.xex` and `data/big.bin` of `big` bytes, then some
/// padding.
pub fn partition(big: usize) -> Vec<u8> {
    let (root, data, xex, file) = (0x21, 0x22, 0x23, 0x30);
    let mut image = vec![0; file * SECTOR + big + 64 * 1024];
    let descriptor = 0x20 * SECTOR;
    image[descriptor..descriptor + 20].copy_from_slice(b"MICROSOFT*XBOX*MEDIA");
    image[descriptor + 20..descriptor + 24].copy_from_slice(&(root as u32).to_le_bytes());
    image[descriptor + 24..descriptor + 28].copy_from_slice(&(SECTOR as u32).to_le_bytes());

    let table = &mut image[root * SECTOR..(root + 1) * SECTOR];
    table.fill(0xff);
    entry(table, 0, (0, 7), xex as u32, 0x80, 0x20, "default.xex");
    entry(table, 28, (0, 0), data as u32, SECTOR as u32, 0x10, "data");
    let table = &mut image[data * SECTOR..(data + 1) * SECTOR];
    table.fill(0xff);
    entry(table, 0, (0, 0), file as u32, big as u32, 0x20, "big.bin");

    let executable = &mut image[xex * SECTOR..];
    executable[..4].copy_from_slice(b"XEX2");
    executable[20..24].copy_from_slice(&1u32.to_be_bytes());
    executable[24..28].copy_from_slice(&0x0004_0006u32.to_be_bytes());
    executable[28..32].copy_from_slice(&0x40u32.to_be_bytes());
    executable[0x40..0x44].copy_from_slice(&MEDIA.to_be_bytes());
    executable[0x4c..0x50].copy_from_slice(&TITLE.to_be_bytes());
    executable[0x50..0x54].copy_from_slice(&[2, 0, 1, 1]);

    image[file * SECTOR..file * SECTOR + big].copy_from_slice(&contents(big));
    image
}
