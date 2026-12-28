//! Unpacks a 7z archive into a folder. The archives are taken from the
//! internet, so nothing in one may land outside the folder, and the names are
//! made ones the console's drives accept.

use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};

use sevenz_rust2::{ArchiveReader, Password};

/// The longest name the console's drives hold.
pub const NAME_LIMIT: usize = 42;

const PIECE: usize = 128 << 10;

/// Where an entry goes under the folder, or why it may not. `\` parts a name
/// as `/` does, and a mark FATX has no room for becomes `_`.
pub fn inside(name: &str) -> io::Result<PathBuf> {
    let mut path = PathBuf::new();
    for part in name.split(['/', '\\']).filter(|part| !part.is_empty() && *part != ".") {
        if part == ".." || part.ends_with(':') {
            return Err(refused(format!("{name} points outside the folder")));
        }
        let part: String = part.chars().map(|c| if c.is_control() || "\"*:<>?|".contains(c) { '_' } else { c }).collect();
        if part.chars().count() > NAME_LIMIT {
            return Err(refused(format!("{part} is too long a name for the drive")));
        }
        path.push(part);
    }
    Ok(path)
}

fn refused(why: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}

fn damaged(error: sevenz_rust2::Error) -> io::Error {
    refused(format!("the archive is damaged or of a kind not read: {error}"))
}

/// Unpacks `source` into `folder`, giving the files written. `progress` is told
/// how many bytes are out, of how many, and stops it by returning false, which
/// is an [`io::ErrorKind::Interrupted`] error. `memory` is the most, in bytes,
/// that unpacking may take: an archive asking for more is refused.
pub fn unpack(source: impl Read + Seek, folder: &Path, memory: usize, progress: &mut dyn FnMut(u64, u64) -> bool) -> io::Result<Vec<PathBuf>> {
    let mut archive = ArchiveReader::new_with_memory_limit(source, Password::empty(), memory >> 10).map_err(damaged)?;
    // Told of one archive a thread: the console has few to spare.
    archive.set_thread_count(1);
    let total: u64 = archive.archive().files.iter().map(|entry| entry.size).sum();
    let mut done = 0;
    let mut written = Vec::new();
    let mut failed = None;
    let mut piece = vec![0; PIECE];
    archive
        .for_each_entries(|entry, reader| {
            let mut one = || -> io::Result<()> {
                let relative = inside(&entry.name)?;
                if relative.as_os_str().is_empty() {
                    return Ok(());
                }
                let path = folder.join(relative);
                if entry.is_directory {
                    return fs::create_dir_all(&path);
                }
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent)?;
                }
                let mut out = BufWriter::with_capacity(PIECE, File::create(&path)?);
                loop {
                    let read = reader.read(&mut piece)?;
                    if read == 0 {
                        break;
                    }
                    out.write_all(&piece[..read])?;
                    done += read as u64;
                    if !progress(done, total) {
                        return Err(io::ErrorKind::Interrupted.into());
                    }
                }
                out.flush()?;
                written.push(path);
                Ok(())
            };
            match one() {
                Ok(()) => Ok(true),
                Err(error) => {
                    // The drive's own words name no file.
                    failed = Some(io::Error::new(error.kind(), format!("{}: {error}", entry.name)));
                    Ok(false)
                }
            }
        })
        .map_err(damaged)?;
    match failed {
        Some(error) => Err(error),
        None => Ok(written),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_entries_inside_the_folder() {
        assert_eq!(inside("a\\b/c.xex").unwrap(), Path::new("a").join("b").join("c.xex"));
        assert_eq!(inside("/a/./b").unwrap(), Path::new("a").join("b"));
        assert_eq!(inside("what?.txt").unwrap(), Path::new("what_.txt"));
        assert!(inside("../a").is_err());
        assert!(inside("a/../../b").is_err());
        assert!(inside("Hdd1:/a").is_err());
        assert!(inside(&"x".repeat(43)).is_err());
    }

    /// Archives made by 7-Zip itself, with each of the ways it packs, when it
    /// is there to make them.
    #[test]
    fn unpacks_what_7_zip_makes() {
        let root = std::env::temp_dir().join(format!("xbox360-7z-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let source = root.join("source");
        fs::create_dir_all(source.join("Game/media")).unwrap();
        fs::create_dir_all(source.join("Game/empty")).unwrap();
        // Something like a program, with a few repeats for the filters.
        let program: Vec<u8> = (0..400_000u32).flat_map(|i| (0x4800_0001u32.wrapping_add((i % 977) * 4)).to_be_bytes()).collect();
        let text = b"flux ".repeat(50_000);
        fs::write(source.join("Game/default.xex"), &program).unwrap();
        fs::write(source.join("Game/media/notes.txt"), &text).unwrap();
        let ways: [&[&str]; 6] = [&["-mx9"], &["-mx1"], &["-m0=lzma"], &["-mf=BCJ2"], &["-m0=PPC", "-m1=lzma2"], &["-mx0"]];
        for (i, way) in ways.iter().enumerate() {
            let archive = root.join(format!("{i}.7z"));
            let made = std::process::Command::new("7z").arg("a").args(*way).arg(&archive).arg("Game").current_dir(&source).output();
            if !made.is_ok_and(|made| made.status.success()) {
                eprintln!("7z is not here to make {way:?}");
                continue;
            }
            let out = root.join(format!("out{i}"));
            let mut last = (0, 0);
            let written = unpack(File::open(&archive).unwrap(), &out, 96 << 20, &mut |done, total| {
                last = (done, total);
                true
            });
            let written = written.unwrap_or_else(|error| panic!("{way:?}: {error}"));
            assert_eq!(written.len(), 2, "{way:?}");
            assert!(fs::read(out.join("Game/default.xex")).unwrap() == program, "{way:?}");
            assert!(fs::read(out.join("Game/media/notes.txt")).unwrap() == text, "{way:?}");
            assert!(out.join("Game/empty").is_dir(), "{way:?}");
            assert_eq!(last, ((program.len() + text.len()) as u64, (program.len() + text.len()) as u64));
            let stopped = unpack(File::open(&archive).unwrap(), &out, 96 << 20, &mut |_, _| false);
            assert_eq!(stopped.unwrap_err().kind(), io::ErrorKind::Interrupted, "{way:?}");
        }
        let _ = fs::remove_dir_all(&root);
    }
}
