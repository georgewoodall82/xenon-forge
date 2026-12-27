use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::draw::Rgba8;
use crate::draw::TextureId;
use crate::dxt::Dxt1;
use crate::error::ImageLayoutError;
use crate::error::TextureError;
use crate::image::AlphaMode;
use crate::image::Image;
use crate::skin::SkinId;
use crate::skin::SkinVertex;

/// Largest texture width or height of every backend; the Xenos limit.
pub const MAX_TEXTURE_DIMENSION: u32 = 8192;

/// Borrowed RGBA image, rows top to bottom, no padding, at most
/// [`MAX_TEXTURE_DIMENSION`] in either direction.
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    width: NonZeroU32,
    height: NonZeroU32,
    pixels: &'a [Rgba8],
    alpha_mode: AlphaMode,
}

impl<'a> ImageView<'a> {
    /// A view of premultiplied pixels.
    pub fn new(width: NonZeroU32, height: NonZeroU32, pixels: &'a [Rgba8]) -> Result<Self, ImageLayoutError> {
        Self::with_alpha_mode(width, height, pixels, AlphaMode::Premultiplied)
    }

    pub fn with_alpha_mode(
        width: NonZeroU32,
        height: NonZeroU32,
        pixels: &'a [Rgba8],
        alpha_mode: AlphaMode,
    ) -> Result<Self, ImageLayoutError> {
        check_layout(width, height, pixels.len())?;

        Ok(Self { width, height, pixels, alpha_mode })
    }

    pub fn alpha_mode(&self) -> AlphaMode {
        self.alpha_mode
    }

    pub fn width(&self) -> NonZeroU32 {
        self.width
    }

    pub fn height(&self) -> NonZeroU32 {
        self.height
    }

    /// Exactly `width * height` pixels.
    pub fn pixels(&self) -> &'a [Rgba8] {
        self.pixels
    }
}

/// Texture storage of a backend. The UI runtime uploads decoded images and
/// glyph atlases through it and refers to them by [`TextureId`] in draw lists.
/// A draw command whose texture does not exist draws nothing.
pub trait TextureStore {
    /// Creates a texture of `image`. Straight images
    /// ([`crate::image::AlphaMode::Straight`]) are sampled as render
    /// targets are, see [`Self::create_target`].
    fn create_texture(&mut self, image: Image) -> Result<TextureId, TextureError>;

    /// Creates an opaque texture of DXT1 blocks. A backend that does not
    /// sample them takes their pixels.
    fn create_dxt1_texture(&mut self, picture: Dxt1) -> Result<TextureId, TextureError> {
        self.create_texture(picture.decode())
    }

    /// Replaces the contents of `id`. The size may change. Fails for a
    /// render target.
    fn update_texture(&mut self, id: TextureId, image: Image) -> Result<(), TextureError>;

    /// Creates a render target: a texture that target passes
    /// ([`crate::draw::DrawList::begin_target`]) draw into. Its texels
    /// hold straight (not premultiplied) color, 8 bits per channel, and are
    /// transparent black until a pass draws into it. A command sampling it
    /// filters the straight texels, then multiplies them with the straight
    /// vertex color for the blend modes that
    /// [`crate::draw::BlendMode::uses_straight_source`] names, and
    /// premultiplies them by their alpha before the premultiplied vertex
    /// color for the others.
    fn create_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError>;

    /// Creates a render target with a depth buffer, for 3D meshes
    /// ([`crate::draw::DrawList::push_mesh`]). Unlike [`Self::create_target`]
    /// its texels hold premultiplied color, and are sampled as such. Its size
    /// is limited to what the backend can draw at once.
    fn create_scene_target(&mut self, width: NonZeroU32, height: NonZeroU32) -> Result<TextureId, TextureError>;

    fn destroy_texture(&mut self, id: TextureId) -> Result<(), TextureError>;

    /// Keeps the vertices of a skinned mesh, three to a triangle, for skin
    /// draws ([`crate::draw::DrawList::push_skin`]).
    fn create_skin(&mut self, vertices: &[SkinVertex]) -> Result<SkinId, TextureError>;

    /// Destroys a skin. Draws of it then draw nothing.
    fn destroy_skin(&mut self, id: SkinId) -> Result<(), TextureError>;
}

/// Texture id allocator and map shared by every backend, so that ids
/// behave identically everywhere. Freed slots are reused under a new
/// generation; a slot whose generation is used up is retired.
#[derive(Debug)]
pub struct TextureSlots<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
}

impl<T> TextureSlots<T> {
    pub fn new() -> Self {
        Self { slots: Vec::new(), free: Vec::new() }
    }

    pub fn insert(&mut self, value: T) -> Result<TextureId, TextureError> {
        if let Some(index) = self.free.pop() {
            let slot = &mut self.slots[index as usize];
            slot.value = Some(value);
            return Ok(TextureId::new(index, slot.generation));
        }

        let index = u32::try_from(self.slots.len()).map_err(|_| TextureError::SlotsExhausted)?;
        self.slots.push(Slot { generation: 0, value: Some(value) });

        Ok(TextureId::new(index, 0))
    }

    pub fn get(&self, id: TextureId) -> Option<&T> {
        let slot = self.slots.get(id.slot() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }

        slot.value.as_ref()
    }

    pub fn get_mut(&mut self, id: TextureId) -> Option<&mut T> {
        let slot = self.slots.get_mut(id.slot() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }

        slot.value.as_mut()
    }

    pub fn remove(&mut self, id: TextureId) -> Option<T> {
        let slot = self.slots.get_mut(id.slot() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }

        let value = slot.value.take()?;
        if let Some(generation) = slot.generation.checked_add(1) {
            slot.generation = generation;
            self.free.push(id.slot());
        }

        Some(value)
    }

    /// Puts `value` under `id`, which another `TextureSlots` gave out, and
    /// returns what it replaces. With [`Self::take`], for a map that follows
    /// that one's ids; such a map does not use [`Self::insert`].
    pub fn place(&mut self, id: TextureId, value: T) -> Option<T> {
        let index = id.slot() as usize;
        if index >= self.slots.len() {
            self.slots.resize_with(index + 1, || Slot { generation: 0, value: None });
        }

        let slot = &mut self.slots[index];
        slot.generation = id.generation();
        slot.value.replace(value)
    }

    /// Removes what [`Self::place`] put under `id`, leaving the slot to the
    /// ids' owner.
    pub fn take(&mut self, id: TextureId) -> Option<T> {
        let slot = self.slots.get_mut(id.slot() as usize)?;
        if slot.generation != id.generation() {
            return None;
        }

        slot.value.take()
    }
}

impl<T> Default for TextureSlots<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Checks the size limit and that `pixel_count == width * height`.
pub(crate) fn check_layout(width: NonZeroU32, height: NonZeroU32, pixel_count: usize) -> Result<(), ImageLayoutError> {
    let (width, height) = (width.get(), height.get());
    if width > MAX_TEXTURE_DIMENSION || height > MAX_TEXTURE_DIMENSION {
        return Err(ImageLayoutError::TooLarge { width, height, max: MAX_TEXTURE_DIMENSION });
    }

    // At most 2^26, so the product fits a 32-bit `usize`.
    let expected = width as usize * height as usize;
    if pixel_count != expected {
        return Err(ImageLayoutError::PixelCount { width, height, expected, actual: pixel_count });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_ids_do_not_resolve_after_slot_reuse() {
        let mut slots = TextureSlots::new();
        let first = slots.insert('a').unwrap();
        assert_eq!(slots.remove(first), Some('a'));

        let second = slots.insert('b').unwrap();

        assert_ne!(second, first);
        assert_eq!(slots.get(first), None);
        assert_eq!(slots.remove(first), None);
        assert_eq!(slots.get(second), Some(&'b'));
    }

    #[test]
    fn slot_with_last_generation_is_retired() {
        let mut slots = TextureSlots::new();
        let id = slots.insert(1).unwrap();
        slots.slots[id.slot() as usize].generation = u32::MAX;
        let last = TextureId::new(id.slot(), u32::MAX);

        assert_eq!(slots.remove(last), Some(1));
        let next = slots.insert(2).unwrap();

        assert_ne!(next.slot(), id.slot());
        assert_eq!(slots.get(last), None);
    }

    #[test]
    fn a_following_map_takes_the_owners_ids() {
        let mut owner = TextureSlots::new();
        let mut follower = TextureSlots::new();
        let first = owner.insert(()).unwrap();
        assert_eq!(follower.place(first, 'a'), None);
        owner.remove(first);
        let second = owner.insert(()).unwrap();

        assert_eq!(follower.take(first), Some('a'));
        assert_eq!(follower.place(second, 'b'), None);
        assert_eq!(follower.get(first), None);
        assert_eq!(follower.get(second), Some(&'b'));
    }

    #[test]
    fn image_view_checks_layout() {
        let one = NonZeroU32::MIN;
        let pixels = [Rgba8::WHITE; 2];
        let too_wide = NonZeroU32::new(MAX_TEXTURE_DIMENSION + 1).unwrap();

        assert!(ImageView::new(NonZeroU32::new(2).unwrap(), one, &pixels).is_ok());
        assert_eq!(
            ImageView::new(one, one, &pixels).unwrap_err(),
            ImageLayoutError::PixelCount { width: 1, height: 1, expected: 1, actual: 2 }
        );
        assert_eq!(
            ImageView::new(too_wide, one, &pixels).unwrap_err(),
            ImageLayoutError::TooLarge { width: MAX_TEXTURE_DIMENSION + 1, height: 1, max: MAX_TEXTURE_DIMENSION }
        );
    }
}
