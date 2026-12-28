//! Reading ZIP files without holding them in memory: the list of what is in
//! one, and an entry unpacked a piece at a time into anything that can be
//! written, with its checksum and size checked. A file too big for the list
//! (zip64) is read as well. No encryption, and no methods but stored and
//! deflated, which are all that archives of game files use.

use std::io::{self, Read, Seek, SeekFrom, Write};

use flate2::read::DeflateDecoder;

const END_SIGNATURE: u32 = 0x0605_4b50;
const ZIP64_END_SIGNATURE: u32 = 0x0706_4b50;
const ZIP64_RECORD_SIGNATURE: u32 = 0x0606_4b50;
const CENTRAL_SIGNATURE: u32 = 0x0201_4b50;
const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
/// The end record is at most this far from the end: its fixed part and a
/// comment of up to 64 KiB.
const END_SEARCH: u64 = 22 + 0xffff;
const STORED: u16 = 0;
const DEFLATED: u16 = 8;
/// How much is unpacked at a time.
const PIECE: usize = 128 << 10;

fn bad(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.to_string())
}

fn le16(bytes: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?))
}

fn le32(bytes: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
}

fn le64(bytes: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?))
}

/// One file in an archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    method: u16,
    /// Bytes it takes in the archive.
    pub packed: u64,
    /// Bytes it has once unpacked.
    pub size: u64,
    crc: u32,
    offset: u64,
}

impl Entry {
    pub fn is_dir(&self) -> bool {
        self.name.ends_with('/')
    }
}

/// The files in the archive, in the order it lists them.
pub fn entries<R: Read + Seek>(file: &mut R) -> io::Result<Vec<Entry>> {
    let length = file.seek(SeekFrom::End(0))?;
    let from = length.saturating_sub(END_SEARCH);
    file.seek(SeekFrom::Start(from))?;
    let mut tail = vec![0; (length - from) as usize];
    file.read_exact(&mut tail)?;
    let end = (0..tail.len().saturating_sub(21)).rev().find(|&at| le32(&tail, at) == Some(END_SIGNATURE)).ok_or_else(|| bad("not a zip file"))?;
    let mut count = u64::from(le16(&tail, end + 10).ok_or_else(|| bad("cut short"))?);
    let mut size = u64::from(le32(&tail, end + 12).ok_or_else(|| bad("cut short"))?);
    let mut start = u64::from(le32(&tail, end + 16).ok_or_else(|| bad("cut short"))?);
    // A big archive says so, and has its figures in a record of its own.
    if (count == 0xffff || size == 0xffff_ffff || start == 0xffff_ffff) && end >= 20 && le32(&tail, end - 20) == Some(ZIP64_END_SIGNATURE) {
        let record = le64(&tail, end - 20 + 8).ok_or_else(|| bad("cut short"))?;
        file.seek(SeekFrom::Start(record))?;
        let mut head = [0; 56];
        file.read_exact(&mut head)?;
        if le32(&head, 0) != Some(ZIP64_RECORD_SIGNATURE) {
            return Err(bad("a zip64 record is missing"));
        }
        count = le64(&head, 32).ok_or_else(|| bad("cut short"))?;
        size = le64(&head, 40).ok_or_else(|| bad("cut short"))?;
        start = le64(&head, 48).ok_or_else(|| bad("cut short"))?;
    }
    if size > 64 << 20 || count > 1 << 20 {
        return Err(bad("the list of files is too big"));
    }
    file.seek(SeekFrom::Start(start))?;
    let mut list = vec![0; size as usize];
    file.read_exact(&mut list)?;
    let mut found = Vec::new();
    let mut at = 0;
    while at < list.len() && (found.len() as u64) < count {
        if le32(&list, at) != Some(CENTRAL_SIGNATURE) {
            return Err(bad("the list of files is damaged"));
        }
        let flags = le16(&list, at + 8).ok_or_else(|| bad("cut short"))?;
        if flags & 1 != 0 {
            return Err(bad("an encrypted zip"));
        }
        let method = le16(&list, at + 10).ok_or_else(|| bad("cut short"))?;
        let crc = le32(&list, at + 16).ok_or_else(|| bad("cut short"))?;
        let mut packed = u64::from(le32(&list, at + 20).ok_or_else(|| bad("cut short"))?);
        let mut unpacked = u64::from(le32(&list, at + 24).ok_or_else(|| bad("cut short"))?);
        let name_length = usize::from(le16(&list, at + 28).ok_or_else(|| bad("cut short"))?);
        let extra_length = usize::from(le16(&list, at + 30).ok_or_else(|| bad("cut short"))?);
        let comment_length = usize::from(le16(&list, at + 32).ok_or_else(|| bad("cut short"))?);
        let mut offset = u64::from(le32(&list, at + 42).ok_or_else(|| bad("cut short"))?);
        let name_at = at + 46;
        let name = String::from_utf8_lossy(list.get(name_at..name_at + name_length).ok_or_else(|| bad("cut short"))?).into_owned();
        let extra = list.get(name_at + name_length..name_at + name_length + extra_length).ok_or_else(|| bad("cut short"))?;
        // The figures that did not fit are in the extra field 1, in order.
        let mut field = 0;
        while field + 4 <= extra.len() {
            let (id, length) = (le16(extra, field).unwrap_or(0), usize::from(le16(extra, field + 2).unwrap_or(0)));
            if id == 1 {
                let mut take = field + 4;
                let mut next = |wanted: bool, value: &mut u64| {
                    if wanted {
                        if let Some(big) = le64(extra, take) {
                            *value = big;
                        }
                        take += 8;
                    }
                };
                next(unpacked == 0xffff_ffff, &mut unpacked);
                next(packed == 0xffff_ffff, &mut packed);
                next(offset == 0xffff_ffff, &mut offset);
            }
            field += 4 + length;
        }
        found.push(Entry { name, method, packed, size: unpacked, crc, offset });
        at = name_at + name_length + extra_length + comment_length;
    }
    Ok(found)
}

impl Entry {
    /// Whether this is what [`follow`] unpacked, giving `came`: the first file
    /// of the archive, of that size and checksum.
    pub fn followed_as(&self, came: (u64, u32)) -> bool {
        (self.offset, self.size, self.crc) == (0, came.0, came.1)
    }
}

/// Copies all of `source` into `out`, and says how much there was and its
/// checksum. More than `most` bytes is an error.
fn pour<R: Read, W: Write>(source: &mut R, out: &mut W, most: u64, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<(u64, u32)> {
    let mut check = crc32fast::Hasher::new();
    let mut piece = vec![0; PIECE];
    let mut done = 0u64;
    loop {
        let read = source.read(&mut piece)?;
        if read == 0 {
            break;
        }
        check.update(&piece[..read]);
        out.write_all(&piece[..read])?;
        done += read as u64;
        if !progress(done) {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
        }
        if done > most {
            return Err(bad("it came out larger than it should"));
        }
    }
    Ok((done, check.finalize()))
}

/// Unpacks the first file of an archive that is still arriving: `source` gives
/// the archive from its first byte, and need not seek. Only a deflated file can
/// be had this way, since it says for itself where it ends.
///
/// Nothing is checked here, what the file should come to being listed at the
/// end of the archive: compare the size and checksum given with those of
/// [`entries`] once it is all there, and that the entry is at offset 0.
pub fn follow<R: Read, W: Write>(source: &mut R, out: &mut W, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<(u64, u32)> {
    let mut head = [0; 30];
    source.read_exact(&mut head)?;
    if le32(&head, 0) != Some(LOCAL_SIGNATURE) {
        return Err(bad("the file's header is missing"));
    }
    if le16(&head, 6).unwrap_or(0) & 1 != 0 {
        return Err(bad("an encrypted zip"));
    }
    if le16(&head, 8) != Some(DEFLATED) {
        return Err(bad("a way of packing that cannot be followed"));
    }
    let skip = u64::from(le16(&head, 26).unwrap_or(0)) + u64::from(le16(&head, 28).unwrap_or(0));
    io::copy(&mut source.by_ref().take(skip), &mut io::sink())?;
    pour(&mut DeflateDecoder::new(io::BufReader::with_capacity(PIECE, source)), out, u64::MAX, progress)
}

/// Unpacks `entry` into `out`, telling `progress` how many bytes it has put
/// there so far, and checks the size and checksum at the end: an error says
/// that it did not come out as it went in. `progress` answers whether to go
/// on; if not, this stops with an [`io::ErrorKind::Interrupted`] error.
pub fn extract<R: Read + Seek, W: Write>(file: &mut R, entry: &Entry, out: &mut W, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<()> {
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut head = [0; 30];
    file.read_exact(&mut head)?;
    if le32(&head, 0) != Some(LOCAL_SIGNATURE) {
        return Err(bad("the file's header is missing"));
    }
    let skip = u64::from(le16(&head, 26).unwrap_or(0)) + u64::from(le16(&head, 28).unwrap_or(0));
    file.seek(SeekFrom::Current(skip as i64))?;
    let packed = file.take(entry.packed);
    let mut source: Box<dyn Read + '_> = match entry.method {
        STORED => Box::new(packed),
        DEFLATED => Box::new(DeflateDecoder::new(io::BufReader::with_capacity(PIECE, packed))),
        _ => return Err(bad("a way of packing that is not supported")),
    };
    let (done, crc) = pour(&mut source, out, entry.size, progress)?;
    if done != entry.size {
        return Err(bad("it came out short"));
    }
    if crc != entry.crc {
        return Err(bad("it came out wrong: the checksum differs"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Cursor;

    fn put16(out: &mut Vec<u8>, value: u16) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    fn put32(out: &mut Vec<u8>, value: u32) {
        out.extend_from_slice(&value.to_le_bytes());
    }

    /// An archive of these files, each stored or deflated.
    fn archive(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut list = Vec::new();
        for (name, data, deflate) in files {
            let packed = if *deflate {
                let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
                encoder.write_all(data).unwrap();
                encoder.finish().unwrap()
            } else {
                data.to_vec()
            };
            let crc = crc32fast::hash(data);
            let method = if *deflate { DEFLATED } else { STORED };
            let offset = out.len() as u32;
            put32(&mut out, LOCAL_SIGNATURE);
            for value in [20, 0, method] {
                put16(&mut out, value);
            }
            put32(&mut out, 0);
            put32(&mut out, crc);
            put32(&mut out, packed.len() as u32);
            put32(&mut out, data.len() as u32);
            put16(&mut out, name.len() as u16);
            put16(&mut out, 0);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&packed);

            put32(&mut list, CENTRAL_SIGNATURE);
            for value in [20, 20, 0, method] {
                put16(&mut list, value);
            }
            put32(&mut list, 0);
            put32(&mut list, crc);
            put32(&mut list, packed.len() as u32);
            put32(&mut list, data.len() as u32);
            put16(&mut list, name.len() as u16);
            for value in [0, 0, 0, 0] {
                put16(&mut list, value);
            }
            put32(&mut list, 0);
            put32(&mut list, offset);
            list.extend_from_slice(name.as_bytes());
        }
        let start = out.len() as u32;
        out.extend_from_slice(&list);
        put32(&mut out, END_SIGNATURE);
        for value in [0, 0, files.len() as u16, files.len() as u16] {
            put16(&mut out, value);
        }
        put32(&mut out, list.len() as u32);
        put32(&mut out, start);
        put16(&mut out, 0);
        out
    }

    fn unpack(zip: &[u8], name: &str) -> io::Result<Vec<u8>> {
        let mut file = Cursor::new(zip.to_vec());
        let entry = entries(&mut file)?.into_iter().find(|e| e.name == name).unwrap();
        let mut out = Vec::new();
        extract(&mut file, &entry, &mut out, &mut |_| true)?;
        Ok(out)
    }

    #[test]
    fn lists_and_unpacks_stored_and_deflated_files() {
        let big: Vec<u8> = (0..400_000u32).map(|i| (i % 251) as u8 ^ (i >> 9) as u8).collect();
        let zip = archive(&[("a.txt", b"hello hello hello hello", true), ("dir/b.bin", &big, true), ("c.bin", b"plain", false)]);
        let names: Vec<_> = entries(&mut Cursor::new(zip.clone())).unwrap().into_iter().map(|e| e.name).collect();
        assert_eq!(names, ["a.txt", "dir/b.bin", "c.bin"]);
        assert_eq!(unpack(&zip, "a.txt").unwrap(), b"hello hello hello hello");
        assert_eq!(unpack(&zip, "dir/b.bin").unwrap(), big);
        assert_eq!(unpack(&zip, "c.bin").unwrap(), b"plain");
    }

    #[test]
    fn notices_damage() {
        let mut zip = archive(&[("c.bin", b"plain text here", false)]);
        // A byte of the data changed.
        zip[30 + 5 + 3] ^= 0xff;
        assert!(unpack(&zip, "c.bin").unwrap_err().to_string().contains("checksum"));
        assert!(entries(&mut Cursor::new(b"not a zip at all, not even close".to_vec())).is_err());
    }

    #[test]
    fn follows_the_first_file_of_an_archive_still_coming() {
        let big: Vec<u8> = (0..400_000u32).map(|i| (i % 251) as u8 ^ (i >> 9) as u8).collect();
        let zip = archive(&[("disc.iso", &big, true)]);
        // Given a little at a time, and no more than that can be had.
        let mut source = io::BufReader::with_capacity(7, &zip[..]);
        let mut out = Vec::new();
        let came = follow(&mut source, &mut out, &mut |_| true).unwrap();
        assert!(out == big);
        let listed = entries(&mut Cursor::new(zip)).unwrap().remove(0);
        assert!(listed.followed_as(came));
        let stored = archive(&[("c.bin", b"plain", false)]);
        assert!(follow(&mut &stored[..], &mut io::sink(), &mut |_| true).is_err());
    }

    #[test]
    fn stops_when_told_to() {
        let zip = archive(&[("a", &vec![7; 300_000], true)]);
        let mut file = Cursor::new(zip);
        let entry = entries(&mut file).unwrap().remove(0);
        let error = extract(&mut file, &entry, &mut io::sink(), &mut |_| false).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
    }

    #[test]
    fn reports_progress() {
        let zip = archive(&[("a", &vec![7; 300_000], true)]);
        let mut file = Cursor::new(zip);
        let entry = entries(&mut file).unwrap().remove(0);
        let mut last = 0;
        extract(&mut file, &entry, &mut io::sink(), &mut |done| {
            last = done;
            true
        })
        .unwrap();
        assert_eq!(last, 300_000);
    }
}
