//! Skinned meshes: vertices that joints move. The store keeps them once
//! ([`crate::texture::TextureStore::create_skin`]) and each draw poses them
//! ([`crate::draw::DrawList::push_skin`]), so a moving figure costs its
//! caller only the joints of each pose.

use alloc::vec::Vec;

use crate::draw::Rgba8;
use crate::draw::TextureId;

/// Most joints of a [`Pose`].
pub const MAX_JOINTS: usize = 255;

/// A skin in a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SkinId(pub TextureId);

/// A vertex of a skin, in the bind pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinVertex {
    pub position: [f32; 3],
    /// Either way round: the light falls on the side that faces the camera.
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Multiplied by the light on the vertex. The part of full alpha that it
    /// lacks is added as rim light ([`Lighting::rim`]).
    pub color: Rgba8,
    /// The joints that pull on it, as indices into [`Pose::joints`].
    pub joints: [u8; 4],
    /// How hard each joint pulls, out of 255. They add up to 255.
    pub weights: [u8; 4],
}

/// Where a joint takes a vertex: the rows that give, from the bind position
/// `(x, y, z, 1)`, the horizontal and vertical position and the distance `w`
/// from the camera.
pub type JointRows = [[f32; 4]; 3];

/// The light on a skin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lighting {
    /// Towards the lamp, of length 1, in the space the normals are posed in.
    pub direction: [f32; 3],
    /// Light from all round.
    pub ambient: f32,
    /// Light from the lamp on a surface that faces it.
    pub diffuse: f32,
    /// Light added along the edges, where the surface turns away from the
    /// camera: `rim * (1 - n.z)^3 * (1 - color alpha)`.
    pub rim: f32,
}

/// How a draw poses a skin. A vertex is moved by the blend of its joints'
/// rows, to `(x, y, w)`, and drawn at `(x, y) / w + center` pixels with
/// depth `1 - near_depth / w`. Its normal is the blend of the rows applied to
/// the bind normal, times `normal_scale`, made 1 long and turned to have
/// `z >= 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    /// At most [`MAX_JOINTS`]; a vertex's joints are below this count.
    pub joints: Vec<JointRows>,
    pub center: [f32; 2],
    pub near_depth: f32,
    pub normal_scale: [f32; 3],
    pub lighting: Lighting,
}
