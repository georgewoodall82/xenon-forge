//! DXT1 (BC1): blocks of 4 by 4 pixels in 8 bytes, an eighth of the size of
//! the pixels, sampled by the GPU as they are. Opaque pictures only.

use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::draw::Rgba8;
use crate::image::Image;
use crate::texture::MAX_TEXTURE_DIMENSION;

/// Pixels along a side of a block.
pub const BLOCK: u32 = 4;
/// Words of a block: its two colours and two pairs of rows of indices.
pub const BLOCK_WORDS: usize = 4;

/// A picture as DXT1 blocks.
#[derive(Clone, Debug)]
pub struct Dxt1 {
    width: NonZeroU32,
    height: NonZeroU32,
    words: Vec<u16>,
}

fn blocks(width: u32, height: u32) -> Option<usize> {
    let fits = |side: u32| side > 0 && side % BLOCK == 0 && side <= MAX_TEXTURE_DIMENSION;
    (fits(width) && fits(height)).then(|| (width / BLOCK) as usize * (height / BLOCK) as usize)
}

impl Dxt1 {
    /// Blocks in rows from the top, [`BLOCK_WORDS`] words each, of a picture
    /// whose sides are multiples of [`BLOCK`].
    pub fn new(width: NonZeroU32, height: NonZeroU32, words: Vec<u16>) -> Option<Self> {
        (blocks(width.get(), height.get())? * BLOCK_WORDS == words.len()).then_some(Self { width, height, words })
    }

    /// Compresses a picture. `None` where a side is not a multiple of
    /// [`BLOCK`] or a pixel is not opaque.
    pub fn compress(image: &Image) -> Option<Self> {
        let (width, height) = (image.width().get(), image.height().get());
        let count = blocks(width, height)?;
        let pixels = image.pixels();
        if pixels.iter().any(|pixel| pixel.alpha() != u8::MAX) {
            return None;
        }
        let mut words = Vec::with_capacity(count * BLOCK_WORDS);
        for top in (0..height).step_by(BLOCK as usize) {
            for left in (0..width).step_by(BLOCK as usize) {
                let block = core::array::from_fn(|at| {
                    let (x, y) = (left + at as u32 % BLOCK, top + at as u32 / BLOCK);
                    let pixel = pixels[(y * width + x) as usize];
                    [pixel.red(), pixel.green(), pixel.blue()].map(i32::from)
                });
                words.extend_from_slice(&encode(&block));
            }
        }
        Some(Self { width: image.width(), height: image.height(), words })
    }

    /// The pixels, for a renderer that does not sample blocks.
    pub fn decode(&self) -> Image {
        let width = self.width.get() as usize;
        let across = width / BLOCK as usize;
        let mut pixels = alloc::vec![Rgba8::new(0, 0, 0, 0); width * self.height.get() as usize];
        for (at, block) in self.words.chunks_exact(BLOCK_WORDS).enumerate() {
            let colours = palette(block[0], block[1]);
            let indices = u32::from(block[2]) | u32::from(block[3]) << 16;
            for pixel in 0..16 {
                let index = (indices >> (pixel * 2) & 3) as usize;
                let [r, g, b] = colours[index].map(|channel| channel as u8);
                // With the colours this way round the last index is clear.
                let clear = block[0] <= block[1] && index == 3;
                let (x, y) = (at % across * BLOCK as usize + pixel % 4, at / across * BLOCK as usize + pixel / 4);
                pixels[y * width + x] = if clear { Rgba8::new(0, 0, 0, 0) } else { Rgba8::new(r, g, b, u8::MAX) };
            }
        }
        Image::new(self.width, self.height, pixels).expect("a pixel for each of the size")
    }

    pub fn width(&self) -> NonZeroU32 {
        self.width
    }

    pub fn height(&self) -> NonZeroU32 {
        self.height
    }

    pub fn words(&self) -> &[u16] {
        &self.words
    }
}

/// A colour in 5, 6 and 5 bits.
fn pack([r, g, b]: [i32; 3]) -> u16 {
    let bits = |channel: i32, most: i32| (channel.clamp(0, 255) * most + 127) / 255;
    (bits(r, 31) << 11 | bits(g, 63) << 5 | bits(b, 31)) as u16
}

fn unpack(colour: u16) -> [i32; 3] {
    let (r, g, b) = (i32::from(colour >> 11), i32::from(colour >> 5 & 63), i32::from(colour & 31));
    [r << 3 | r >> 2, g << 2 | g >> 4, b << 3 | b >> 2]
}

/// The four colours a block with these two can hold.
fn palette(first: u16, second: u16) -> [[i32; 3]; 4] {
    let (a, b) = (unpack(first), unpack(second));
    let mix = |wa: i32, wb: i32| core::array::from_fn(|c| (a[c] * wa + b[c] * wb) / (wa + wb));
    if first > second { [a, b, mix(2, 1), mix(1, 2)] } else { [a, b, mix(1, 1), [0; 3]] }
}

/// A block with its colours, its indices and how far from the pixels it is.
struct Fit {
    colours: [u16; 2],
    indices: u32,
    error: i32,
}

/// The nearest block with colours near `a` and `b`.
fn fit(pixels: &[[i32; 3]; 16], a: [i32; 3], b: [i32; 3]) -> Fit {
    let (mut first, mut second) = (pack(a), pack(b));
    if first < second {
        core::mem::swap(&mut first, &mut second);
    }
    let colours = palette(first, second);
    // The four lie on a line from the second to the first, a third apart, so
    // the nearest is found by how far along it a pixel is.
    let [far, near, ..] = colours;
    let axis: [i32; 3] = core::array::from_fn(|c| far[c] - near[c]);
    let length: i32 = axis.iter().map(|a| a * a).sum();
    let (mut indices, mut error) = (0, 0);
    for (at, pixel) in pixels.iter().enumerate() {
        // Two equal colours leave only the first index clear of the clear one.
        let best = if first == second {
            0
        } else {
            let along = 6 * ((pixel[0] - near[0]) * axis[0] + (pixel[1] - near[1]) * axis[1] + (pixel[2] - near[2]) * axis[2]);
            // The index of the second colour, the thirds, then the first.
            let step = usize::from(along > length) + usize::from(along > 3 * length) + usize::from(along > 5 * length);
            [1, 3, 2, 0][step]
        };
        let colour = colours[best as usize];
        indices |= best << (at * 2);
        error += (0..3).map(|c| (pixel[c] - colour[c]) * (pixel[c] - colour[c])).sum::<i32>();
    }
    Fit { colours: [first, second], indices, error }
}

/// The two colours that come nearest the pixels with these indices kept.
fn refit(pixels: &[[i32; 3]; 16], indices: u32) -> Option<[[i32; 3]; 2]> {
    // Thirds of the first colour in each index's.
    const SHARE: [i64; 4] = [3, 0, 2, 1];
    let (mut aa, mut ab, mut bb) = (0i64, 0i64, 0i64);
    let (mut ap, mut bp) = ([0i64; 3], [0i64; 3]);
    for (at, pixel) in pixels.iter().enumerate() {
        let a = SHARE[(indices >> (at * 2) & 3) as usize];
        let b = 3 - a;
        aa += a * a;
        ab += a * b;
        bb += b * b;
        for c in 0..3 {
            ap[c] += a * i64::from(pixel[c]);
            bp[c] += b * i64::from(pixel[c]);
        }
    }
    let determinant = aa * bb - ab * ab;
    if determinant == 0 {
        return None;
    }
    let solve = |x: i64| (x * 3 / determinant).clamp(0, 255) as i32;
    Some([core::array::from_fn(|c| solve(bb * ap[c] - ab * bp[c])), core::array::from_fn(|c| solve(aa * bp[c] - ab * ap[c]))])
}

fn encode(pixels: &[[i32; 3]; 16]) -> [u16; BLOCK_WORDS] {
    let mut low = [255; 3];
    let mut high = [0; 3];
    for pixel in pixels {
        for c in 0..3 {
            low[c] = low[c].min(pixel[c]);
            high[c] = high[c].max(pixel[c]);
        }
    }
    // The diagonal of the box the colours fill: each channel runs with the
    // widest one or against it.
    let middle: [i32; 3] = core::array::from_fn(|c| (low[c] + high[c]) / 2);
    let widest = (0..3).max_by_key(|&c| high[c] - low[c]).unwrap_or(1);
    for c in (0..3).filter(|&c| c != widest) {
        let along: i32 = pixels.iter().map(|p| (p[c] - middle[c]) * (p[widest] - middle[widest])).sum();
        if along < 0 {
            core::mem::swap(&mut low[c], &mut high[c]);
        }
    }
    // Drawn in a little, as most pixels are not at the ends.
    for c in 0..3 {
        let inset = (high[c] - low[c]) / 16;
        high[c] -= inset;
        low[c] += inset;
    }
    let mut best = fit(pixels, high, low);
    if let Some([a, b]) = refit(pixels, best.indices) {
        let better = fit(pixels, a, b);
        if better.error < best.error {
            best = better;
        }
    }
    let [first, second] = best.colours;
    [first, second, best.indices as u16, (best.indices >> 16) as u16]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: u32, height: u32, colour: impl Fn(u32, u32) -> [u8; 3]) -> Image {
        let pixels = (0..width * height).map(|at| {
            let [r, g, b] = colour(at % width, at / width);
            Rgba8::new(r, g, b, 255)
        });
        Image::new(NonZeroU32::new(width).unwrap(), NonZeroU32::new(height).unwrap(), pixels.collect()).unwrap()
    }

    fn worst(image: &Image) -> i32 {
        let back = Dxt1::compress(image).unwrap().decode();
        let channels = |p: &Rgba8| [p.red(), p.green(), p.blue(), p.alpha()].map(i32::from);
        image.pixels().iter().zip(back.pixels()).flat_map(|(a, b)| channels(a).into_iter().zip(channels(b)).map(|(a, b)| (a - b).abs())).max().unwrap()
    }

    #[test]
    fn colours_that_fit_come_back_exactly() {
        assert_eq!(worst(&picture(8, 8, |x, _| if x % 2 == 0 { [255, 0, 0] } else { [0, 0, 255] })), 0);
        assert_eq!(worst(&picture(4, 4, |_, _| [255, 255, 255])), 0);
    }

    #[test]
    fn gradients_come_back_close() {
        assert!(worst(&picture(64, 16, |x, y| [(x * 4) as u8, (y * 8) as u8, 128])) <= 24);
        assert!(worst(&picture(64, 4, |x, _| [(x * 4) as u8, 255 - (x * 4) as u8, 40])) <= 12);
    }

    #[test]
    fn only_whole_blocks_of_opaque_pixels_are_taken() {
        assert!(Dxt1::compress(&picture(6, 4, |_, _| [0; 3])).is_none());
        let clear = Image::new(NonZeroU32::new(4).unwrap(), NonZeroU32::new(4).unwrap(), alloc::vec![Rgba8::new(0, 0, 0, 0); 16]).unwrap();
        assert!(Dxt1::compress(&clear).is_none());
    }
}
