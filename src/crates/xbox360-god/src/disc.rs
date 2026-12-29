//! Reading XDVDFS, the file system of Xbox discs, and the executable's header.

use std::collections::HashSet;
use std::io::{self, Read, Seek, SeekFrom, Write};

use crate::bad;

const SECTOR: u64 = 0x800;
const MAGIC: &[u8; 20] = b"MICROSOFT*XBOX*MEDIA";
/// Where the volume descriptor is from the start of the game partition.
const DESCRIPTOR: u64 = 0x20 * SECTOR;
/// Where the game partition may start in an image: a bare partition, then the
/// discs of the three layouts (XGD3, XGD2, XGD1), after their video.
const PARTITIONS: [u64; 4] = [0, 0x0208_0000, 0x0fd9_0000, 0x1830_0000];
const MAX_DEPTH: usize = 64;
const MAX_ENTRIES: usize = 100_000;
const MAX_TABLE: u32 = 16 << 20;

/// Takes a whole disc image and passes only its game partition on to `out`.
/// It holds on to no more than it needs to tell where that starts.
pub struct Locator<W> {
    out: W,
    held: Vec<u8>,
    /// Where in the image `held` starts.
    at: u64,
    /// The partition start being looked at.
    next: usize,
    found: bool,
}

impl<W: Write> Locator<W> {
    pub fn new(out: W) -> Locator<W> {
        Locator { out, held: Vec::new(), at: 0, next: 0, found: false }
    }

    /// Carries on in the middle of a partition already found, whose writer
    /// `out` is.
    pub fn resume(out: W) -> Locator<W> {
        Locator { out, held: Vec::new(), at: 0, next: 0, found: true }
    }

    /// The writer, once the partition has been found and all of it that has
    /// come has gone there.
    pub fn found(&mut self) -> Option<&mut W> {
        self.found.then_some(&mut self.out)
    }

    /// The writer, once the whole image has been given; an error if it held
    /// no game partition.
    pub fn finish(mut self) -> io::Result<W> {
        if !self.found {
            return Err(bad("not an Xbox disc image"));
        }
        self.out.flush()?;
        Ok(self.out)
    }

    fn look(&mut self) -> io::Result<()> {
        loop {
            let Some(&start) = PARTITIONS.get(self.next) else {
                return Err(bad("not an Xbox disc image"));
            };
            if self.at < start {
                let drop = (start - self.at).min(self.held.len() as u64) as usize;
                self.held.drain(..drop);
                self.at += drop as u64;
            }
            let magic = (start + DESCRIPTOR).saturating_sub(self.at) as usize;
            if self.at < start || self.held.len() < magic + SECTOR as usize {
                return Ok(());
            }
            if &self.held[magic..magic + MAGIC.len()] == MAGIC {
                self.found = true;
                self.out.write_all(&self.held)?;
                self.held = Vec::new();
                return Ok(());
            }
            self.next += 1;
        }
    }
}

impl<W: Write> Write for Locator<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.found {
            self.out.write_all(bytes)?;
        } else {
            // A little at a time, so that what is before a partition is let go.
            for piece in bytes.chunks(64 << 10) {
                if self.found {
                    self.out.write_all(piece)?;
                } else {
                    self.held.extend_from_slice(piece);
                    self.look()?;
                }
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

/// What an executable says it is, which names a package and fills its header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Execution {
    pub media_id: u32,
    pub title_id: u32,
    pub platform: u8,
    pub executable_type: u8,
    pub disc_number: u8,
    pub disc_count: u8,
}

/// A file on the disc.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscFile {
    /// Its folders and then its name.
    pub path: Vec<String>,
    /// Where it starts in the partition.
    pub offset: u64,
    pub size: u64,
}

/// What a game partition holds.
#[derive(Clone, Debug)]
pub struct Disc {
    pub execution: Execution,
    /// A game of the first Xbox, started by `default.xbe`.
    pub original: bool,
    /// The bytes from the start of the partition to the end of the last thing
    /// on it. What follows is padding.
    pub used: u64,
    pub files: Vec<DiscFile>,
    /// Every folder, parents before what is in them.
    pub folders: Vec<Vec<String>>,
    /// There is a `default.xex` or `default.xbe` to start it by.
    pub bootable: bool,
}

fn le32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn read_at<R: Read + Seek>(volume: &mut R, at: u64, out: &mut [u8]) -> io::Result<()> {
    volume.seek(SeekFrom::Start(at))?;
    volume.read_exact(out).map_err(|error| if error.kind() == io::ErrorKind::UnexpectedEof { bad("the disc image is cut short") } else { error })
}

struct Entry {
    name: String,
    directory: bool,
    sector: u32,
    size: u32,
}

/// The entries of one directory. They are a binary tree, linked by offsets in
/// words from the start of the table, which is the one thing about their
/// layout that can be relied on.
fn walk(table: &[u8]) -> io::Result<Vec<Entry>> {
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut pending = vec![0usize];
    if table.is_empty() {
        return Ok(entries);
    }
    while let Some(at) = pending.pop() {
        if !seen.insert(at) {
            return Err(bad("a directory on the disc goes round in a circle"));
        }
        let head = table.get(at..at + 14).ok_or_else(|| bad("a directory on the disc is damaged"))?;
        let (left, right) = (u16::from_le_bytes([head[0], head[1]]), u16::from_le_bytes([head[2], head[3]]));
        // How some tools mark an empty table.
        if left == 0xffff && right == 0xffff {
            continue;
        }
        let name = table.get(at + 14..at + 14 + usize::from(head[13])).ok_or_else(|| bad("a directory on the disc is damaged"))?;
        let name = String::from_utf8_lossy(name).into_owned();
        // Names become paths on the drive.
        if name.is_empty() || name == "." || name == ".." || name.contains(['/', '\\', ':', '\0']) {
            return Err(bad("a file on the disc has a name that cannot be used"));
        }
        entries.push(Entry { name, directory: head[12] & 0x10 != 0, sector: le32(head, 4), size: le32(head, 8) });
        for link in [left, right] {
            if link != 0 {
                pending.push(usize::from(link) * 4);
            }
        }
    }
    entries.sort_by_cached_key(|entry| entry.name.to_ascii_lowercase());
    Ok(entries)
}

impl Disc {
    /// Reads the game partition `volume`, which starts at its first byte and
    /// is `length` long.
    pub fn read<R: Read + Seek>(volume: &mut R, length: u64) -> io::Result<Disc> {
        let disc = Self::read_any(volume, length)?;
        if !disc.bootable {
            return Err(bad("there is no game to start on this disc"));
        }
        Ok(disc)
    }

    /// As [`read`](Self::read), but takes a disc with nothing to start, whose
    /// `execution` then says nothing.
    pub fn read_any<R: Read + Seek>(volume: &mut R, length: u64) -> io::Result<Disc> {
        let mut head = [0; 28];
        read_at(volume, DESCRIPTOR, &mut head)?;
        if &head[..20] != MAGIC {
            return Err(bad("not an Xbox disc image"));
        }
        let mut disc = Disc { execution: Execution::default(), original: false, used: DESCRIPTOR + SECTOR, files: Vec::new(), folders: Vec::new(), bootable: true };
        let mut tables = vec![(Vec::new(), le32(&head, 20), le32(&head, 24))];
        disc.used = disc.used.max(u64::from(le32(&head, 20)) * SECTOR + u64::from(le32(&head, 24)));
        let mut seen = HashSet::new();
        while let Some((path, sector, size)) = tables.pop() {
            if size > MAX_TABLE || path.len() > MAX_DEPTH || !seen.insert(sector) {
                return Err(bad("a directory on the disc is damaged"));
            }
            let mut table = vec![0; size as usize];
            read_at(volume, u64::from(sector) * SECTOR, &mut table)?;
            for entry in walk(&table)? {
                if disc.files.len() + disc.folders.len() >= MAX_ENTRIES {
                    return Err(bad("the disc holds too many files"));
                }
                let offset = u64::from(entry.sector) * SECTOR;
                if entry.size > 0 {
                    disc.used = disc.used.max(offset + u64::from(entry.size));
                }
                let mut child: Vec<String> = path.clone();
                child.push(entry.name);
                if entry.directory {
                    disc.folders.push(child.clone());
                    if entry.size > 0 {
                        tables.push((child, entry.sector, entry.size));
                    }
                } else {
                    disc.files.push(DiscFile { path: child, offset, size: u64::from(entry.size) });
                }
            }
        }
        if disc.used > length {
            return Err(bad("the disc image is cut short"));
        }
        disc.folders.sort_by_key(Vec::len);
        let root = |name: &str| disc.files.iter().find(|file| file.path.len() == 1 && file.path[0].eq_ignore_ascii_case(name)).map(|file| file.offset);
        if let Some(at) = root("default.xex") {
            disc.execution = xex(volume, at)?;
        } else if let Some(at) = root("default.xbe") {
            disc.execution = xbe(volume, at)?;
            disc.original = true;
        } else {
            disc.bootable = false;
        }
        Ok(disc)
    }
}

fn xex<R: Read + Seek>(volume: &mut R, at: u64) -> io::Result<Execution> {
    let mut head = [0; 24];
    read_at(volume, at, &mut head)?;
    if &head[..4] != b"XEX2" {
        return Err(bad("default.xex is not an executable"));
    }
    let count = u32::from_be_bytes([head[20], head[21], head[22], head[23]]);
    for index in 0..u64::from(count.min(256)) {
        let mut field = [0; 8];
        read_at(volume, at + 24 + index * 8, &mut field)?;
        // The execution id.
        if field[..4] != [0x00, 0x04, 0x00, 0x06] {
            continue;
        }
        let value = u32::from_be_bytes([field[4], field[5], field[6], field[7]]);
        let mut id = [0; 20];
        read_at(volume, at + u64::from(value), &mut id)?;
        let word = |i: usize| u32::from_be_bytes([id[i], id[i + 1], id[i + 2], id[i + 3]]);
        // The media id, two versions, the title id and four bytes.
        return Ok(Execution { media_id: word(0), title_id: word(12), platform: id[16], executable_type: id[17], disc_number: id[18], disc_count: id[19] });
    }
    Err(bad("default.xex does not say what it is"))
}

fn xbe<R: Read + Seek>(volume: &mut R, at: u64) -> io::Result<Execution> {
    let mut head = [0; 0x11c];
    read_at(volume, at, &mut head)?;
    if &head[..4] != b"XBEH" {
        return Err(bad("default.xbe is not an executable"));
    }
    let certificate = le32(&head, 0x118).checked_sub(le32(&head, 0x104)).ok_or_else(|| bad("default.xbe is damaged"))?;
    let mut id = [0; 4];
    read_at(volume, at + u64::from(certificate) + 8, &mut id)?;
    Ok(Execution { media_id: 0, title_id: u32::from_le_bytes(id), platform: 0, executable_type: 0, disc_number: 1, disc_count: 1 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_image;
    use std::io::Cursor;

    #[test]
    fn finds_the_partition_however_the_image_comes() {
        let partition = test_image::partition(3 * 1024 * 1024);
        for start in [0, PARTITIONS[1]] {
            let mut image = vec![0x5a; start as usize];
            image.extend_from_slice(&partition);
            for piece in [1000, 1 << 20, image.len()] {
                let mut locator = Locator::new(Vec::new());
                for part in image.chunks(piece) {
                    locator.write_all(part).unwrap();
                }
                assert!(locator.finish().unwrap() == partition, "start {start:#x}, pieces of {piece}");
            }
        }
        let mut locator = Locator::new(Vec::new());
        locator.write_all(&vec![0; 1 << 20]).unwrap();
        assert!(locator.finish().is_err());
    }

    #[test]
    fn reads_what_is_on_a_disc() {
        let partition = test_image::partition(3 * 1024 * 1024);
        let disc = Disc::read(&mut Cursor::new(&partition), partition.len() as u64).unwrap();
        assert_eq!(disc.execution.title_id, test_image::TITLE);
        assert_eq!(disc.execution.media_id, test_image::MEDIA);
        assert!(!disc.original);
        assert_eq!(disc.folders, [vec!["data".to_string()]]);
        let names: Vec<String> = disc.files.iter().map(|f| f.path.join("/")).collect();
        assert_eq!(names, ["default.xex", "data/big.bin"]);
        let big = &disc.files[1];
        assert_eq!(disc.used, big.offset + big.size);
        assert!(partition[big.offset as usize..][..big.size as usize] == test_image::contents(big.size as usize));
        // Cut short of its last file.
        assert!(Disc::read(&mut Cursor::new(&partition), disc.used - 1).is_err());
    }
}
