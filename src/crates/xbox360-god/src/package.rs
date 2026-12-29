//! Writing a Games on Demand package: the partition cut into parts of about
//! 163 MB, each hashed block by block, and a header that names the game and
//! seals the hashes.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use sha1::{Digest, Sha1};

use crate::disc::Execution;
use crate::{BLOCK, bad};

const BLOCKS_PER_SUBPART: u64 = 0xcc;
const SUBPARTS_PER_PART: u64 = 0xcb;
const BLOCKS_PER_PART: u64 = BLOCKS_PER_SUBPART * SUBPARTS_PER_PART;
const SUBPART: usize = (BLOCKS_PER_SUBPART * BLOCK) as usize;
/// A part that is full: its data and its lists of hashes.
const PART_BYTES: u64 = (BLOCKS_PER_PART + SUBPARTS_PER_PART + 1) * BLOCK;
const EMPTY_HEADER: &[u8] = include_bytes!("empty_live.bin");
/// How much of a part gathers before it is written.
const GATHERED: usize = 4 << 20;
/// The most an icon in a header may weigh.
pub const MAX_ICON: usize = 0x4000;
const GAME_ON_DEMAND: u32 = 0x7000;
const ORIGINAL_XBOX: u32 = 0x5000;

fn part_path(folder: &Path, part: u64) -> PathBuf {
    folder.join(format!("Data{part:04}"))
}

/// A block of SHA-1 digests, of blocks or of other such lists.
struct Hashes {
    bytes: [u8; BLOCK as usize],
    length: usize,
}

impl Hashes {
    fn new() -> Hashes {
        Hashes { bytes: [0; BLOCK as usize], length: 0 }
    }

    fn add(&mut self, data: &[u8]) {
        self.push(&Sha1::digest(data).into());
    }

    fn push(&mut self, digest: &[u8; 20]) {
        self.bytes[self.length..self.length + 20].copy_from_slice(digest);
        self.length += 20;
    }

    fn digest(&self) -> [u8; 20] {
        Sha1::digest(self.bytes).into()
    }

    /// The list at the start of the part file at `path`.
    fn read(path: &Path) -> io::Result<Hashes> {
        let mut list = Hashes::new();
        File::open(path)?.read_exact(&mut list.bytes)?;
        list.length = list.bytes.chunks_exact(20).position(|digest| digest == [0; 20]).map_or(list.bytes.len() / 20 * 20, |count| count * 20);
        Ok(list)
    }
}

/// Writes the parts of a package from a game partition given in order.
pub struct PackageWriter {
    folder: PathBuf,
    /// What has not made up a subpart yet.
    held: Vec<u8>,
    part: Option<(BufWriter<File>, Hashes)>,
    subparts: u64,
    parts: u64,
    length: u64,
    /// Microseconds spent hashing.
    hashed: Arc<AtomicU32>,
}

impl PackageWriter {
    /// Parts are written into `folder`, which is made if need be.
    pub fn new(folder: &Path) -> io::Result<PackageWriter> {
        fs::create_dir_all(folder)?;
        Ok(PackageWriter { folder: folder.to_path_buf(), held: Vec::with_capacity(SUBPART), part: None, subparts: 0, parts: 0, length: 0, hashed: Arc::default() })
    }

    /// Counts the microseconds spent hashing, for a caller that wants to know
    /// where the time goes. It only grows, until whoever reads it takes it.
    pub fn hashing(&self) -> Arc<AtomicU32> {
        self.hashed.clone()
    }

    /// Bytes taken so far.
    pub fn length(&self) -> u64 {
        self.length
    }

    /// For a partition that ends early, since only its first `needed` bytes
    /// matter: lets go of a last block that is not all there, if it is past
    /// them.
    pub fn trim(&mut self, needed: u64) {
        let over = self.held.len() % BLOCK as usize;
        if self.length - over as u64 >= needed {
            self.held.truncate(self.held.len() - over);
            self.length -= over as u64;
        }
    }

    /// Sees that all it has taken is on the drive or in what this gives, from
    /// which [`resume`](Self::resume) carries on.
    pub fn save(&mut self) -> io::Result<Vec<u8>> {
        let mut state = Vec::with_capacity(self.held.len() + BLOCK as usize + 64);
        for number in [self.parts, self.subparts, self.length] {
            state.extend_from_slice(&number.to_le_bytes());
        }
        state.push(u8::from(self.part.is_some()));
        if let Some((file, master)) = &mut self.part {
            file.flush()?;
            file.get_ref().sync_all()?;
            state.extend_from_slice(&master.bytes);
        }
        state.extend_from_slice(&self.held);
        Ok(state)
    }

    /// Carries on with the parts in `folder` from `state`, which
    /// [`save`](Self::save) gave. What was written after that is written over.
    pub fn resume(folder: &Path, state: &[u8]) -> io::Result<PackageWriter> {
        let short = || bad("what was kept of the package is damaged");
        let number = |index: usize| state.get(index * 8..index * 8 + 8).and_then(|bytes| bytes.try_into().ok()).map(u64::from_le_bytes).ok_or_else(short);
        let (parts, subparts, length) = (number(0)?, number(1)?, number(2)?);
        let mut held = &state[25.min(state.len())..];
        let mut part = None;
        if *state.get(24).ok_or_else(short)? != 0 {
            let mut master = Hashes::new();
            master.bytes.copy_from_slice(held.get(..BLOCK as usize).ok_or_else(short)?);
            master.length = subparts as usize * 20;
            held = &held[BLOCK as usize..];
            let mut file = OpenOptions::new().write(true).open(part_path(folder, parts))?;
            let written = (1 + subparts * (BLOCKS_PER_SUBPART + 1)) * BLOCK;
            if subparts >= SUBPARTS_PER_PART || file.metadata()?.len() < written {
                return Err(short());
            }
            file.set_len(written)?;
            file.seek(SeekFrom::Start(written))?;
            part = Some((BufWriter::with_capacity(GATHERED, file), master));
        }
        let in_parts = (parts * SUBPARTS_PER_PART + if part.is_some() { subparts } else { 0 }) * SUBPART as u64;
        if held.len() >= SUBPART || in_parts + held.len() as u64 != length || (0..parts).any(|part| fs::metadata(part_path(folder, part)).map_or(0, |found| found.len()) != PART_BYTES) {
            return Err(short());
        }
        let mut all = Vec::with_capacity(SUBPART);
        all.extend_from_slice(held);
        Ok(PackageWriter { folder: folder.to_path_buf(), held: all, part, subparts, parts, length, hashed: Arc::default() })
    }

    /// Reads what [`save`](Self::save) has just seen onto the drive: all but
    /// the last little of what was taken.
    pub fn so_far(&self) -> Package {
        Package { folder: self.folder.clone(), parts: self.parts + u64::from(self.part.is_some()), length: self.length - self.held.len() as u64, at: 0, open: None }
    }

    fn subpart(&mut self) -> io::Result<()> {
        if self.part.is_none() {
            let mut file = BufWriter::with_capacity(GATHERED, File::create(part_path(&self.folder, self.parts))?);
            // Room for the list, which is known once the part is full.
            file.write_all(&[0; BLOCK as usize])?;
            self.part = Some((file, Hashes::new()));
            self.subparts = 0;
        }
        let Some((file, master)) = self.part.as_mut() else {
            return Ok(());
        };
        let started = Instant::now();
        let mut list = Hashes::new();
        for block in self.held.chunks(BLOCK as usize) {
            list.add(block);
        }
        master.add(&list.bytes);
        self.hashed.fetch_add(started.elapsed().as_micros() as u32, Ordering::Relaxed);
        file.write_all(&list.bytes)?;
        file.write_all(&self.held)?;
        self.held.clear();
        self.subparts += 1;
        if self.subparts == SUBPARTS_PER_PART {
            self.close()?;
        }
        Ok(())
    }

    fn close(&mut self) -> io::Result<()> {
        if let Some((mut file, master)) = self.part.take() {
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&master.bytes)?;
            file.flush()?;
            file.get_ref().sync_all()?;
            self.parts += 1;
        }
        Ok(())
    }

    /// Writes what is left. The package still needs [`Package::seal`].
    pub fn finish(mut self) -> io::Result<Package> {
        if !self.held.is_empty() {
            self.subpart()?;
        }
        self.close()?;
        if self.parts == 0 {
            return Err(bad("there is nothing to make a package of"));
        }
        Ok(Package { folder: self.folder, parts: self.parts, length: self.length, at: 0, open: None })
    }
}

impl Write for PackageWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let take = bytes.len().min(SUBPART - self.held.len());
        self.held.extend_from_slice(&bytes[..take]);
        self.length += take as u64;
        if self.held.len() == SUBPART {
            self.subpart()?;
        }
        Ok(take)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The parts of a package. Reading it gives back the partition they were made
/// from.
pub struct Package {
    folder: PathBuf,
    parts: u64,
    length: u64,
    at: u64,
    open: Option<(u64, File)>,
}

impl Read for Package {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.at >= self.length || out.is_empty() {
            return Ok(0);
        }
        let block = self.at / BLOCK;
        let (part, within) = (block / BLOCKS_PER_PART, block % BLOCKS_PER_PART);
        let (subpart, index) = (within / BLOCKS_PER_SUBPART, within % BLOCKS_PER_SUBPART);
        // The part's list, the subparts before, and this one's list.
        let offset = (1 + subpart * (BLOCKS_PER_SUBPART + 1) + 1 + index) * BLOCK + self.at % BLOCK;
        // As far as the data runs on without a list in the way.
        let run = (BLOCKS_PER_SUBPART - index) * BLOCK - self.at % BLOCK;
        let take = (out.len() as u64).min(run).min(self.length - self.at) as usize;
        if self.open.as_ref().is_none_or(|(open, _)| *open != part) {
            self.open = Some((part, File::open(part_path(&self.folder, part))?));
        }
        let Some((_, file)) = self.open.as_mut() else {
            return Ok(0);
        };
        file.seek(SeekFrom::Start(offset))?;
        let read = file.read(&mut out[..take])?;
        if read == 0 {
            return Err(bad("a part of the package is cut short"));
        }
        self.at += read as u64;
        Ok(read)
    }
}

impl Seek for Package {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let at = match to {
            SeekFrom::Start(at) => Some(at),
            SeekFrom::Current(by) => self.at.checked_add_signed(by),
            SeekFrom::End(by) => self.length.checked_add_signed(by),
        };
        self.at = at.ok_or_else(|| bad("a seek to before the start"))?;
        Ok(self.at)
    }
}

/// The header of a sealed package, and where it belongs under
/// `Content/0000000000000000`.
pub struct Header {
    pub bytes: Vec<u8>,
    /// The title id's folder.
    pub title: String,
    /// The content type's folder, under it.
    pub content_type: String,
    /// The header's file name. The parts go in the folder of this name with
    /// `.data` after it, beside the header.
    pub name: String,
}

impl Package {
    pub fn length(&self) -> u64 {
        self.length
    }

    /// The names of the part files in the folder.
    pub fn part_names(&self) -> Vec<String> {
        (0..self.parts).map(|part| format!("Data{part:04}")).collect()
    }

    /// Drops the parts that hold only padding, chains the hashes of the rest
    /// and builds the header. `used` is [`crate::Disc::used`]; `title` is the
    /// game's name and `icon` a PNG of at most [`MAX_ICON`] bytes.
    pub fn seal(&mut self, execution: &Execution, original: bool, used: u64, title: &str, icon: Option<&[u8]>) -> io::Result<Header> {
        let blocks = used.min(self.length).div_ceil(BLOCK).max(1);
        let parts = blocks.div_ceil(BLOCKS_PER_PART);
        if parts > self.parts {
            return Err(bad("the package is missing parts"));
        }
        self.open = None;
        for part in parts..self.parts {
            fs::remove_file(part_path(&self.folder, part))?;
        }
        self.parts = parts;
        self.length = self.length.min(parts * BLOCKS_PER_PART * BLOCK);

        // Each part's list ends with the digest of the next part's, so the
        // header's digest of the first vouches for them all.
        let mut list = Hashes::read(&part_path(&self.folder, parts - 1))?;
        for part in (0..parts - 1).rev() {
            let path = part_path(&self.folder, part);
            let mut before = Hashes::read(&path)?;
            before.push(&list.digest());
            let mut file = OpenOptions::new().write(true).open(&path)?;
            file.write_all(&before.bytes)?;
            file.sync_all()?;
            list = before;
        }
        let last = fs::metadata(part_path(&self.folder, parts - 1))?.len();
        let size = last + (parts - 1) * PART_BYTES;

        let content_type = if original { ORIGINAL_XBOX } else { GAME_ON_DEMAND };
        let name = format!("{:08X}", if original { execution.title_id } else { execution.media_id });
        let mut header = EMPTY_HEADER.to_vec();
        let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
        put(0x0344, &content_type.to_be_bytes());
        put(0x0354, &execution.media_id.to_be_bytes());
        put(0x0360, &execution.title_id.to_be_bytes());
        put(0x0364, &[execution.platform, execution.executable_type, execution.disc_number, execution.disc_count]);
        put(0x037d, &list.digest());
        put(0x0392, &(blocks as u32).to_be_bytes()[1..]);
        put(0x0395, &[0, 0]);
        // Little-endian, unlike all around it.
        put(0x03a0, &(parts as u32).to_le_bytes());
        put(0x03a4, &((size / 0x100) as u32).to_be_bytes());
        let mut units: Vec<u8> = title.encode_utf16().take(63).flat_map(u16::to_be_bytes).collect();
        units.extend_from_slice(&[0, 0]);
        put(0x0411, &units);
        put(0x1691, &units);
        if let Some(icon) = icon.filter(|icon| icon.len() <= MAX_ICON) {
            put(0x1712, &(icon.len() as u32).to_be_bytes());
            put(0x1716, &(icon.len() as u32).to_be_bytes());
            put(0x171a, icon);
            put(0x571a, icon);
        }
        for at in [0x035b, 0x035f, 0x0391] {
            put(at, &[0]);
        }
        let digest: [u8; 20] = Sha1::digest(&header[0x0344..0x0344 + 0xacbc]).into();
        header[0x032c..0x0340].copy_from_slice(&digest);
        Ok(Header { bytes: header, title: format!("{:08X}", execution.title_id), content_type: format!("{content_type:08X}"), name })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Disc, test_image};

    #[test]
    fn makes_a_package_that_reads_back_and_is_sealed() {
        let folder = std::env::temp_dir().join(format!("xbox360-god-{}", std::process::id()));
        // Enough subparts that the part is written in several goes.
        let partition = test_image::partition(13 * 1024 * 1024 + 123);
        let mut writer = PackageWriter::new(&folder).unwrap();
        for piece in partition.chunks(70_001) {
            writer.write_all(piece).unwrap();
        }
        let mut package = writer.finish().unwrap();
        assert_eq!(package.part_names(), ["Data0000"]);

        let disc = Disc::read(&mut package, partition.len() as u64).unwrap();
        assert_eq!(disc.execution.title_id, test_image::TITLE);
        let mut all = Vec::new();
        package.seek(SeekFrom::Start(0)).unwrap();
        package.read_to_end(&mut all).unwrap();
        assert!(all == partition);

        let header = package.seal(&disc.execution, false, disc.used, "A Game", Some(b"png")).unwrap();
        assert_eq!((header.title.as_str(), header.content_type.as_str(), header.name.as_str()), ("4D5307E6", "00007000", "1234ABCD"));
        assert_eq!(header.bytes.len(), EMPTY_HEADER.len());
        assert_eq!(&header.bytes[..4], b"LIVE");
        // Every block is vouched for, from the header down.
        let part = fs::read(part_path(&folder, 0)).unwrap();
        assert_eq!(header.bytes[0x037d..0x0391], Sha1::digest(&part[..4096])[..]);
        let mut at = 4096;
        for (number, subpart) in partition.chunks(SUBPART).enumerate() {
            assert_eq!(part[number * 20..][..20], Sha1::digest(&part[at..at + 4096])[..]);
            for (index, block) in subpart.chunks(4096).enumerate() {
                assert_eq!(part[at + index * 20..][..20], Sha1::digest(block)[..]);
            }
            at += 4096 + subpart.len();
        }
        assert_eq!(at, part.len());
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_partition_ended_early_is_trimmed_to_whole_blocks() {
        let folder = std::env::temp_dir().join(format!("xbox360-god-trim-{}", std::process::id()));
        let partition = test_image::partition(1_000_000);
        let used = Disc::read(&mut io::Cursor::new(&partition), partition.len() as u64).unwrap().used;
        let mut writer = PackageWriter::new(&folder).unwrap();
        writer.write_all(&partition[..used.next_multiple_of(BLOCK) as usize + 5000]).unwrap();
        writer.trim(used);
        assert_eq!(writer.length(), used.next_multiple_of(BLOCK) + BLOCK);
        // One that is needed stays.
        writer.trim(used + 2 * BLOCK);
        let mut package = writer.finish().unwrap();
        let length = package.length();
        let disc = Disc::read(&mut package, length).unwrap();
        assert_eq!(disc.used, used);
        package.seal(&disc.execution, false, disc.used, "A Game", None).unwrap();
        assert!(fs::metadata(part_path(&folder, 0)).unwrap().len().is_multiple_of(BLOCK));
        fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn carries_on_from_where_it_was_saved() {
        let folders = ["whole", "again"].map(|name| std::env::temp_dir().join(format!("xbox360-god-{name}-{}", std::process::id())));
        // More than one part, so that saving falls in the second as well.
        let partition = test_image::partition(PART_BYTES as usize + 5_000_000);
        let mut whole = PackageWriter::new(&folders[0]).unwrap();
        whole.write_all(&partition).unwrap();
        whole.finish().unwrap();

        let mut writer = PackageWriter::new(&folders[1]).unwrap();
        let mut at = 0;
        for stop in [100, SUBPART, SUBPART * 7 + 12345, partition.len() - 2_000_000, partition.len()] {
            writer.write_all(&partition[at..stop]).unwrap();
            let state = writer.save().unwrap();
            let mut read = Vec::new();
            writer.so_far().read_to_end(&mut read).unwrap();
            assert!(read == partition[..stop / SUBPART * SUBPART]);
            // Written on past what was saved, and then lost.
            writer.write_all(&vec![0xee; 3_000_000]).unwrap();
            drop(writer);
            assert!(PackageWriter::resume(&folders[1], &state[..state.len() - 1]).is_err());
            // One more part may have been begun.
            writer = PackageWriter::resume(&folders[1], &state).unwrap();
            at = stop;
        }
        let package = writer.finish().unwrap();
        for name in package.part_names() {
            assert!(fs::read(folders[0].join(&name)).unwrap() == fs::read(folders[1].join(&name)).unwrap(), "{name}");
        }
        for folder in folders {
            fs::remove_dir_all(folder).unwrap();
        }
    }
}
