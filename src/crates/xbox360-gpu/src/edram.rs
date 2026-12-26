//! The layout of the 10 MiB of EDRAM the GPU draws into, and of multisampled
//! surfaces in it.

/// Pixels per EDRAM tile row and rows per tile at 32 bpp and one sample, and
/// the EDRAM size in tiles (D3D's limit in 0x92123C48).
pub(crate) const TILE_WIDTH: u32 = 80;
pub(crate) const TILE_HEIGHT: u32 = 16;
pub(crate) const TILES: u32 = 0x800;

/// Samples of each pixel of a frame. More than one smooths the edges of
/// triangles; the frame is then drawn in bands that fit the EDRAM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Samples {
    #[default]
    One,
    Two,
    Four,
}

impl Samples {
    /// Samples across and down a pixel: a pair is one above the other.
    const fn grid(self) -> (u32, u32) {
        match self {
            Self::One => (1, 1),
            Self::Two => (1, 2),
            Self::Four => (2, 2),
        }
    }

    /// The field of the surface register (0x2000).
    pub(crate) const fn surface_field(self) -> u32 {
        (match self {
            Self::One => 0,
            Self::Two => 1,
            Self::Four => 2,
        }) << 16
    }

    /// PA_SC_AA_CONFIG (0x2301) as Direct3D sets it: one less than the number
    /// of samples in bits 0-2, and the farthest one's distance from the pixel's
    /// center in bits 13-16. With the number itself there, a retail console
    /// left half of every frame unwritten.
    pub(crate) const fn aa_config(self) -> u32 {
        match self {
            Self::One => 0,
            Self::Two => 1 | 4 << 13,
            Self::Four => 3 | 6 << 13,
        }
    }

    /// The sample field of the copy control register (0x2318): sample 0, or
    /// the average of the pair or of all four.
    pub(crate) const fn resolve_select(self) -> u32 {
        (match self {
            Self::One => 0,
            Self::Two => 4,
            Self::Four => 6,
        }) << 4
    }

    /// Whether the rasterizer takes more than one sample.
    pub(crate) const fn multisampled(self) -> bool {
        !matches!(self, Self::One)
    }

    /// EDRAM tiles of a color buffer of `width` by `height` pixels.
    pub(crate) const fn tiles(self, width: u32, height: u32) -> u32 {
        let (across, down) = self.grid();
        (width * across).div_ceil(TILE_WIDTH) * (height * down).div_ceil(TILE_HEIGHT)
    }

    /// Rows of pixels of a frame `width` wide that fit the EDRAM at once, in
    /// whole rows of `align`, which resolves can start at.
    pub(crate) const fn band_height(self, width: u32, align: u32) -> u32 {
        let (across, down) = self.grid();
        let rows = TILES / (width * across).div_ceil(TILE_WIDTH) * TILE_HEIGHT / down;
        let rows = rows / align * align;
        if rows < align { align } else { rows }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_1080p_frame_is_drawn_whole_or_in_bands() {
        assert!(Samples::One.band_height(1920, 32) >= 1080);
        assert_eq!(Samples::Two.band_height(1920, 32), 672);
        assert_eq!(Samples::Four.band_height(1920, 32), 320);
        assert_eq!(Samples::Four.band_height(1280, 32), 512);
    }

    #[test]
    fn the_sample_count_register_is_as_direct3d_sets_it() {
        assert_eq!([Samples::One, Samples::Two, Samples::Four].map(Samples::aa_config), [0, 0x8001, 0xc003]);
    }

    #[test]
    fn every_band_fits_the_edram() {
        for samples in [Samples::One, Samples::Two, Samples::Four] {
            for width in [640, 1024, 1280, 1440, 1920] {
                assert!(samples.tiles(width, samples.band_height(width, 32)) <= TILES);
            }
        }
    }
}
