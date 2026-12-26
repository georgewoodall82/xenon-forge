//! The sounds, and mixing those that are playing into the driver's frames.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::AtomicU32;
use core::sync::atomic::Ordering;

/// Samples of each channel a second that the driver takes.
pub const SAMPLE_RATE: u32 = 48_000;
/// Samples of each channel in one frame.
pub const FRAME_SAMPLES: usize = 256;
/// Front left, front right, centre, low frequency, back left and back right.
pub const CHANNELS: usize = 6;
/// A frame holds all of a channel's samples, then all of the next's.
pub const FRAME_FLOATS: usize = FRAME_SAMPLES * CHANNELS;
/// Sounds that can play at once.
const VOICES: usize = 8;

/// A sound, in stereo at [`SAMPLE_RATE`].
#[derive(Debug)]
pub struct Clip {
    samples: Box<[[f32; 2]]>,
}

impl Clip {
    /// Converts 16-bit samples of one or two channels, interleaved, at
    /// `rate` a second. Other rates are interpolated in a straight line.
    /// `None` for no samples or a shape that is not taken.
    pub fn from_pcm16(rate: u32, channels: usize, samples: &[i16]) -> Option<Self> {
        if rate == 0 || !(1..=2).contains(&channels) || samples.len() < channels {
            return None;
        }
        let at = |index: usize| {
            let frame = &samples[index * channels..];
            [frame[0], frame[channels - 1]].map(|s| f32::from(s) / 32768.0)
        };
        let frames = samples.len() / channels;
        let length = (frames as u64 * u64::from(SAMPLE_RATE)).div_ceil(u64::from(rate)) as usize;
        let samples = (0..length)
            .map(|i| {
                let from = i as u64 * u64::from(rate);
                let index = ((from / u64::from(SAMPLE_RATE)) as usize).min(frames - 1);
                let part = (from % u64::from(SAMPLE_RATE)) as f32 / SAMPLE_RATE as f32;
                let (a, b) = (at(index), at((index + 1).min(frames - 1)));
                [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part]
            })
            .collect::<Vec<_>>();
        Some(Self { samples: samples.into_boxed_slice() })
    }

    /// Samples of each channel.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
struct Voice {
    clip: usize,
    at: usize,
}

/// The sounds and those of them that are playing.
#[derive(Debug)]
pub struct Mixer {
    clips: Vec<Clip>,
    voices: [Option<Voice>; VOICES],
}

impl Mixer {
    pub fn new(clips: Vec<Clip>) -> Self {
        Self { clips, voices: [None; VOICES] }
    }

    /// Starts `clip` from its beginning. With every voice taken, the one that
    /// has played longest gives way. An unknown clip is ignored.
    pub fn play(&mut self, clip: usize) {
        if clip >= self.clips.len() {
            return;
        }
        let slot = self.voices.iter().position(Option::is_none).unwrap_or_else(|| {
            let played = |i: &usize| self.voices[*i].map_or(0, |v| v.at);
            (0..VOICES).max_by_key(played).unwrap_or(0)
        });
        self.voices[slot] = Some(Voice { clip, at: 0 });
    }

    /// Writes the next frame: the playing sounds on the front two channels,
    /// kept within full scale, and silence on the rest.
    pub fn fill(&mut self, frame: &mut [f32; FRAME_FLOATS]) {
        frame.fill(0.0);
        let (left, rest) = frame.split_at_mut(FRAME_SAMPLES);
        let right = &mut rest[..FRAME_SAMPLES];
        for slot in &mut self.voices {
            let Some(voice) = slot else { continue };
            let samples = &self.clips[voice.clip].samples[voice.at..];
            for ((l, r), sample) in left.iter_mut().zip(right.iter_mut()).zip(samples) {
                *l += sample[0];
                *r += sample[1];
            }
            voice.at += FRAME_SAMPLES;
            if samples.len() <= FRAME_SAMPLES {
                *slot = None;
            }
        }
        for sample in left.iter_mut().chain(right) {
            *sample = sample.clamp(-1.0, 1.0);
        }
    }
}

/// Requests kept until the mixing thread takes them.
const REQUESTS: u32 = 16;

/// Sounds asked for by one thread and started by another.
#[derive(Debug, Default)]
pub struct Requests {
    slots: [AtomicU32; REQUESTS as usize],
    written: AtomicU32,
    read: AtomicU32,
}

impl Requests {
    /// Adds a request. Only one thread may add. `false` when full.
    pub fn push(&self, clip: usize) -> bool {
        let written = self.written.load(Ordering::Relaxed);
        if written.wrapping_sub(self.read.load(Ordering::Acquire)) >= REQUESTS {
            return false;
        }
        self.slots[(written % REQUESTS) as usize].store(clip as u32, Ordering::Relaxed);
        self.written.store(written.wrapping_add(1), Ordering::Release);
        true
    }

    /// Takes the oldest request. Only one thread may take.
    pub fn pop(&self) -> Option<usize> {
        let read = self.read.load(Ordering::Relaxed);
        if read == self.written.load(Ordering::Acquire) {
            return None;
        }
        let clip = self.slots[(read % REQUESTS) as usize].load(Ordering::Relaxed);
        self.read.store(read.wrapping_add(1), Ordering::Release);
        Some(clip as usize)
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn frame(mixer: &mut Mixer) -> [f32; FRAME_FLOATS] {
        let mut frame = [9.0; FRAME_FLOATS];
        mixer.fill(&mut frame);
        frame
    }

    #[test]
    fn a_mono_sound_at_half_the_rate_is_stretched_onto_both_channels() {
        let clip = Clip::from_pcm16(24_000, 1, &[0, 16384, 0]).unwrap();
        assert_eq!(clip.len(), 6);
        assert_eq!(clip.samples[1], [0.25, 0.25]);
        assert_eq!(clip.samples[2], [0.5, 0.5]);
        assert!(Clip::from_pcm16(48_000, 6, &[0; 12]).is_none());
        assert!(Clip::from_pcm16(48_000, 2, &[]).is_none());
    }

    #[test]
    fn a_sound_goes_to_the_front_channels_and_ends() {
        let samples: Vec<i16> = (0..600).map(|i| if i % 2 == 0 { 8192 } else { -8192 }).collect();
        let mut mixer = Mixer::new(vec![Clip::from_pcm16(SAMPLE_RATE, 2, &samples).unwrap()]);
        assert_eq!(frame(&mut mixer), [0.0; FRAME_FLOATS]);
        mixer.play(0);
        mixer.play(7);
        let first = frame(&mut mixer);
        assert_eq!((first[0], first[FRAME_SAMPLES]), (0.25, -0.25));
        assert!(first[2 * FRAME_SAMPLES..].iter().all(|&s| s == 0.0));
        // 300 samples: the second frame holds the last 44, the third nothing.
        let second = frame(&mut mixer);
        assert_eq!((second[43], second[44]), (0.25, 0.0));
        assert_eq!(frame(&mut mixer), [0.0; FRAME_FLOATS]);
    }

    #[test]
    fn sounds_add_up_to_full_scale_at_most() {
        let loud = Clip::from_pcm16(SAMPLE_RATE, 1, &[24576; 512]).unwrap();
        let mut mixer = Mixer::new(vec![loud]);
        for _ in 0..VOICES + 3 {
            mixer.play(0);
        }
        assert_eq!(frame(&mut mixer)[0], 1.0);
    }

    #[test]
    fn requests_come_out_in_order_and_are_dropped_when_full() {
        let requests = Requests::default();
        for i in 0..REQUESTS as usize {
            assert!(requests.push(i));
        }
        assert!(!requests.push(99));
        assert_eq!(requests.pop(), Some(0));
        assert!(requests.push(99));
        let rest: Vec<usize> = core::iter::from_fn(|| requests.pop()).collect();
        assert_eq!(rest.first(), Some(&1));
        assert_eq!(rest.last(), Some(&99));
    }
}
