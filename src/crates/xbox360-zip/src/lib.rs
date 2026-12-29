//! Reading ZIP files without holding them in memory: the list of what is in
//! one, and an entry unpacked a piece at a time into anything that can be
//! written, with its checksum and size checked. A file too big for the list
//! (zip64) is read as well. No encryption, and no methods but stored and
//! deflated, which are all that archives of game files use.
//!
//! An archive that is still arriving is unpacked by [`Stream`], which is given
//! its bytes as they come, and can say where it is in a [`Mark`]: kept on a
//! drive, that carries the unpacking on later from the middle of a file,
//! without what came before.

use std::io::{self, Read, Seek, SeekFrom, Write};

use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::inflate_flags::{TINFL_FLAG_HAS_MORE_INPUT, TINFL_FLAG_STOP_ON_BLOCK_BOUNDARY};
use miniz_oxide::inflate::core::{BlockBoundaryState, DecompressorOxide, decompress};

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
/// How much is read at a time.
const PIECE: usize = 128 << 10;
/// What is unpacked goes round a buffer of this size, a power of two.
const RING: usize = 128 << 10;
/// How far back a deflated file refers to what came before.
const REACH: usize = 32 << 10;
/// The fixed part of the header before each file.
const HEADER: usize = 30;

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
    /// Where its header starts in the archive.
    pub offset: u64,
}

impl Entry {
    pub fn is_dir(&self) -> bool {
        self.name.ends_with('/')
    }
}

/// The files in the archive, in the order it lists them.
pub fn entries<R: Read + Seek>(file: &mut R) -> io::Result<Vec<Entry>> {
    Ok(listing(file)?.0)
}

/// The same, and where in the archive the list of them starts, which is where
/// the last file has ended. Only the end of the archive is read.
pub fn listing<R: Read + Seek>(file: &mut R) -> io::Result<(Vec<Entry>, u64)> {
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
    Ok((found, start))
}

/// What a [`Stream`] comes to in the bytes it is given.
pub enum Event<'a> {
    /// A file begins: this one of those the stream was made for.
    Start(usize),
    /// The next of its bytes.
    Data(&'a [u8]),
    /// All of it has been given, and is what the archive lists.
    End,
    /// Asked for with [`Stream::mark`]: all before it has been given.
    Mark(Mark),
}

/// A place in an archive that unpacking can be carried on from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mark {
    /// The next byte of the archive that is wanted.
    pub at: u64,
    file: u32,
    inside: Option<Inside>,
}

/// Where in a file a mark is.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Inside {
    /// Bytes of it still to come from the archive.
    left: u64,
    done: u64,
    crc: u32,
    /// The bits of the last byte that belong to what follows: how many, and
    /// they themselves.
    bits: (u8, u8),
    /// The last of what was unpacked, which what follows may refer to.
    window: Vec<u8>,
}

impl Mark {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.at.to_le_bytes());
        out.extend_from_slice(&self.file.to_le_bytes());
        out.push(u8::from(self.inside.is_some()));
        if let Some(inside) = &self.inside {
            out.extend_from_slice(&inside.left.to_le_bytes());
            out.extend_from_slice(&inside.done.to_le_bytes());
            out.extend_from_slice(&inside.crc.to_le_bytes());
            out.extend_from_slice(&[inside.bits.0, inside.bits.1]);
            out.extend_from_slice(&inside.window);
        }
        out
    }

    /// What [`to_bytes`](Self::to_bytes) gave, unless it is not that.
    pub fn from_bytes(bytes: &[u8]) -> Option<Mark> {
        let (at, file) = (le64(bytes, 0)?, le32(bytes, 8)?);
        let inside = match bytes.get(12)? {
            0 => None,
            _ => Some(Inside { left: le64(bytes, 13)?, done: le64(bytes, 21)?, crc: le32(bytes, 29)?, bits: (*bytes.get(33)?, *bytes.get(34)?), window: bytes.get(35..)?.to_vec() }),
        };
        let sound = inside.as_ref().is_none_or(|inside| inside.bits.0 < 8 && inside.window.len() <= REACH);
        sound.then_some(Mark { at, file, inside })
    }
}

/// Where a stream is.
enum Stage {
    /// Before a file: as much of its header as has come.
    Header(Vec<u8>),
    /// In what follows the header, the name and more, with this much to go.
    Name(u64),
    Body(Body),
}

struct Body {
    /// Bytes still to come from the archive.
    left: u64,
    done: u64,
    check: crc32fast::Hasher,
    /// None for a file that was only stored.
    inflate: Option<Box<DecompressorOxide>>,
}

/// Unpacks files of an archive from its bytes as they arrive.
pub struct Stream {
    entries: Vec<Entry>,
    file: usize,
    /// The place in the archive of the next byte.
    at: u64,
    stage: Stage,
    ring: Vec<u8>,
    /// Where in the ring the next byte unpacked goes.
    turn: usize,
    marking: bool,
}

impl Stream {
    /// For `entries`, in the order they lie in the archive, whose bytes are to
    /// be given from the first one's offset on.
    pub fn new(entries: Vec<Entry>) -> Stream {
        let at = entries.first().map_or(0, |entry| entry.offset);
        Stream { entries, file: 0, at, stage: Stage::Header(Vec::new()), ring: vec![0; RING], turn: 0, marking: false }
    }

    /// Carries on from `mark`, made for the same entries: the archive's bytes
    /// are to be given from where it says.
    pub fn resume(entries: Vec<Entry>, mark: &Mark) -> io::Result<Stream> {
        let mut stream = Stream::new(entries);
        (stream.file, stream.at) = (mark.file as usize, mark.at);
        if let Some(inside) = &mark.inside {
            let entry = stream.entries.get(stream.file).ok_or_else(|| bad("a mark for another archive"))?;
            let inflate = match entry.method {
                STORED => None,
                DEFLATED => Some(Box::new(DecompressorOxide::from_block_boundary_state(&BlockBoundaryState { num_bits: inside.bits.0, bit_buf: inside.bits.1, ..BlockBoundaryState::default() }))),
                _ => return Err(bad("a way of packing that is not supported")),
            };
            stream.ring[..inside.window.len()].copy_from_slice(&inside.window);
            stream.turn = inside.window.len();
            stream.stage = Stage::Body(Body { left: inside.left, done: inside.done, check: crc32fast::Hasher::new_with_initial_len(inside.crc, inside.done), inflate });
        }
        Ok(stream)
    }

    /// Asks for an [`Event::Mark`] at the next place there can be one: between
    /// the blocks a file is deflated in, or between files.
    pub fn mark(&mut self) {
        self.marking = true;
    }

    /// Whether every file has been had.
    pub fn finished(&self) -> bool {
        self.file >= self.entries.len()
    }

    /// Takes the next bytes of the archive. Those after the last file are of
    /// no interest.
    pub fn feed(&mut self, mut bytes: &[u8], on: &mut dyn FnMut(Event) -> io::Result<()>) -> io::Result<()> {
        while let Some(entry) = self.entries.get(self.file) {
            match &mut self.stage {
                Stage::Header(held) => {
                    // What may lie between one file and the next.
                    let gap = if held.is_empty() { entry.offset.checked_sub(self.at).ok_or_else(|| bad("the files overlap"))? } else { 0 };
                    let skip = gap.min(bytes.len() as u64) as usize;
                    let take = (HEADER - held.len()).min(bytes.len() - skip);
                    held.extend_from_slice(&bytes[skip..skip + take]);
                    bytes = &bytes[skip + take..];
                    self.at += (skip + take) as u64;
                    if held.len() < HEADER {
                        return Ok(());
                    }
                    if le32(held, 0) != Some(LOCAL_SIGNATURE) {
                        return Err(bad("the file's header is missing"));
                    }
                    let length = |at| u64::from(le16(held, at).unwrap_or(0));
                    self.stage = Stage::Name(length(26) + length(28));
                }
                Stage::Name(left) => {
                    let skip = (*left).min(bytes.len() as u64);
                    bytes = &bytes[skip as usize..];
                    self.at += skip;
                    *left -= skip;
                    if *left > 0 {
                        return Ok(());
                    }
                    let inflate = match entry.method {
                        STORED => None,
                        DEFLATED => Some(Box::new(DecompressorOxide::new())),
                        _ => return Err(bad("a way of packing that is not supported")),
                    };
                    self.stage = Stage::Body(Body { left: entry.packed, done: 0, check: crc32fast::Hasher::new(), inflate });
                    self.turn = 0;
                    on(Event::Start(self.file))?;
                }
                Stage::Body(body) => {
                    let input = &bytes[..body.left.min(bytes.len() as u64) as usize];
                    if input.is_empty() && body.left > 0 {
                        return Ok(());
                    }
                    let (used, came, ended, mark) = match &mut body.inflate {
                        None => (input.len(), input, body.left == input.len() as u64, self.marking.then_some((0, 0))),
                        Some(inflate) => {
                            let more = if body.left > input.len() as u64 { TINFL_FLAG_HAS_MORE_INPUT } else { 0 };
                            let stop = if self.marking { TINFL_FLAG_STOP_ON_BLOCK_BOUNDARY } else { 0 };
                            let (status, used, wrote) = decompress(inflate, input, &mut self.ring, self.turn, more | stop);
                            let came = &self.ring[self.turn..self.turn + wrote];
                            self.turn = (self.turn + wrote) & (RING - 1);
                            match status {
                                TINFLStatus::Done => (used, came, true, None),
                                TINFLStatus::HasMoreOutput | TINFLStatus::NeedsMoreInput => (used, came, false, None),
                                TINFLStatus::BlockBoundary => (used, came, false, inflate.block_boundary_state().map(|state| (state.num_bits, state.bit_buf))),
                                TINFLStatus::FailedCannotMakeProgress => return Err(bad("it came out short")),
                                _ => return Err(bad("the file is damaged")),
                            }
                        }
                    };
                    body.check.update(came);
                    body.done += came.len() as u64;
                    if body.done > entry.size {
                        return Err(bad("it came out larger than it should"));
                    }
                    if !came.is_empty() {
                        on(Event::Data(came))?;
                    }
                    bytes = &bytes[used..];
                    self.at += used as u64;
                    body.left -= used as u64;
                    if ended {
                        if body.done != entry.size {
                            return Err(bad("it came out short"));
                        }
                        if body.check.clone().finalize() != entry.crc {
                            return Err(bad("it came out wrong: the checksum differs"));
                        }
                        self.stage = Stage::Header(Vec::new());
                        self.file += 1;
                        on(Event::End)?;
                        if std::mem::take(&mut self.marking) {
                            on(Event::Mark(Mark { at: self.at, file: self.file as u32, inside: None }))?;
                        }
                    } else if let Some(bits) = mark {
                        self.marking = false;
                        // Only what is deflated refers back.
                        let reach = if body.inflate.is_some() { body.done.min(REACH as u64) as usize } else { 0 };
                        let from = (self.turn + RING - reach) & (RING - 1);
                        let window = (0..reach).map(|back| self.ring[(from + back) & (RING - 1)]).collect();
                        on(Event::Mark(Mark { at: self.at, file: self.file as u32, inside: Some(Inside { left: body.left, done: body.done, crc: body.check.clone().finalize(), bits, window }) }))?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Unpacks `entry` into `out`, telling `progress` how many bytes it has put
/// there so far, and checks the size and checksum at the end: an error says
/// that it did not come out as it went in. `progress` answers whether to go
/// on; if not, this stops with an [`io::ErrorKind::Interrupted`] error.
pub fn extract<R: Read + Seek, W: Write>(file: &mut R, entry: &Entry, out: &mut W, progress: &mut dyn FnMut(u64) -> bool) -> io::Result<()> {
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut stream = Stream::new(vec![entry.clone()]);
    let mut piece = vec![0; PIECE];
    let mut done = 0;
    while !stream.finished() {
        let read = file.read(&mut piece)?;
        if read == 0 {
            return Err(bad("the archive is cut short"));
        }
        stream.feed(&piece[..read], &mut |event| {
            if let Event::Data(bytes) = event {
                out.write_all(bytes)?;
                done += bytes.len() as u64;
                if !progress(done) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "stopped"));
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
                miniz_oxide::deflate::compress_to_vec(data, 6)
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

    /// Text that packs somewhat, in many blocks.
    fn varied(length: u32) -> Vec<u8> {
        (0..length).map(|i| if i % 700 < 300 { (i.wrapping_mul(2654435761) >> 19) as u8 & 31 } else { (i % 251) as u8 ^ (i >> 9) as u8 }).collect()
    }

    /// What a stream gives for `zip`, fed `step` bytes at a time from `at`,
    /// asked for a mark at every step.
    fn stream(stream: &mut Stream, zip: &[u8], step: usize, marks: &mut Vec<(Mark, usize)>) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        let at = stream.at as usize;
        for bytes in zip[at..].chunks(step) {
            stream.mark();
            stream.feed(bytes, &mut |event| {
                match event {
                    Event::Data(bytes) => out.extend_from_slice(bytes),
                    Event::Mark(mark) => marks.push((mark, out.len())),
                    Event::Start(_) | Event::End => {}
                }
                Ok(())
            })?;
        }
        Ok(out)
    }

    #[test]
    fn unpacks_as_it_arrives_and_carries_on_from_any_mark() {
        let (first, second) = (varied(900_000), varied(300_000));
        let zip = archive(&[("a.bin", &first, true), ("empty", b"", true), ("b.bin", &second, false), ("none", b"", false), ("c.txt", b"hello hello hello", true)]);
        let all = [&first[..], &second, b"hello hello hello"].concat();
        let list = entries(&mut Cursor::new(zip.clone())).unwrap();
        for step in [1, 977, 50_000, zip.len()] {
            let mut marks = Vec::new();
            let mut whole = Stream::new(list.clone());
            assert!(stream(&mut whole, &zip, step, &mut marks).unwrap() == all, "steps of {step}");
            assert!(whole.finished());
            assert!(!marks.is_empty());
            // Those in the middle of files, and those between them.
            for (mark, had) in marks.iter().step_by(marks.len() / 40 + 1).chain(marks.last()) {
                let kept = Mark::from_bytes(&mark.to_bytes()).unwrap();
                assert_eq!(&kept, mark);
                let mut rest = Stream::resume(list.clone(), &kept).unwrap();
                assert!(stream(&mut rest, &zip, 50_000, &mut Vec::new()).unwrap() == all[*had..], "from {had}");
                assert!(rest.finished());
            }
        }
    }

    #[test]
    fn unpacks_one_file_from_among_others() {
        let (first, second) = (varied(100_000), varied(200_000));
        let zip = archive(&[("a.bin", &first, true), ("b.bin", &second, true), ("c.bin", &first, true)]);
        let one = entries(&mut Cursor::new(zip.clone())).unwrap().remove(1);
        let mut only = Stream::new(vec![one]);
        assert!(stream(&mut only, &zip, 10_000, &mut Vec::new()).unwrap() == second);
    }

    #[test]
    fn a_stream_notices_damage() {
        let data = varied(1_500_000);
        let mut zip = archive(&[("a.bin", &data, true)]);
        let list = entries(&mut Cursor::new(zip.clone())).unwrap();
        let mut marks = Vec::new();
        stream(&mut Stream::new(list.clone()), &zip, 10_000, &mut marks).unwrap();
        // Also in what comes after a mark: the checksum is carried on.
        assert!(marks[0].0.inside.is_some());
        let last = zip.len() - 200;
        zip[last] ^= 0x55;
        assert!(stream(&mut Stream::new(list.clone()), &zip, 10_000, &mut Vec::new()).is_err());
        assert!(stream(&mut Stream::resume(list, &marks[0].0).unwrap(), &zip, 10_000, &mut Vec::new()).is_err());
        assert!(Mark::from_bytes(&marks[0].0.to_bytes()[..20]).is_none());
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
