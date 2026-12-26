//! Triangles with depth, for scene targets. Unlike the rest of the rasterizer
//! this is plain floating point: it shows what a mesh looks like, without
//! promising the same bits on every host.

use xbox360_draw::draw::{Depth, DrawCommand, DrawList, Rgba8};
use xbox360_draw::skin::{Pose, SkinVertex};

use crate::blend::{Blend, ColorEncoding, premultiply};
use crate::shade::TextureRef;

pub(super) struct Surface<'a> {
    pub texels: &'a mut [Rgba8],
    pub depths: &'a mut [f32],
    pub width: u32,
    pub height: u32,
}

/// A corner of a triangle, in pixels of the target.
#[derive(Clone, Copy)]
struct Corner {
    position: [f32; 2],
    depth: f32,
    uv: [f32; 2],
    /// Out of 255.
    colour: [f32; 4],
}

pub(super) fn draw(
    list: &DrawList,
    command: &DrawCommand,
    texture: Option<TextureRef<'_>>,
    skin: &[SkinVertex],
    surface: Surface<'_>,
) {
    let blend = Blend::new(command.blend(), command.color_write(), ColorEncoding::Premultiplied);
    let (width, height) = (surface.width as i32, surface.height as i32);
    let clip = command.clip();
    let (left, top, right, bottom) = clip.map_or((0, 0, width, height), |c| (c.left, c.top, c.right, c.bottom));
    let (left, top, right, bottom) = (left.max(0), top.max(0), right.min(width), bottom.min(height));

    let mut triangle = |[a, b, c]: [Corner; 3]| {
        let (mut a, mut c) = (a, c);
        let area_of = |a: Corner, c: Corner| {
            let (p, q, r) = (a.position, b.position, c.position);
            (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        };
        // One winding, so that the fill rule below holds for both.
        if area_of(a, c) < 0.0 {
            core::mem::swap(&mut a, &mut c);
        }
        let area = area_of(a, c);
        if !(area > 0.0) {
            return;
        }
        let corners = [a, b, c].map(|corner| corner.position);
        let low = |k: usize| corners.iter().fold(f32::MAX, |m, p| m.min(p[k])) as i32;
        let high = |k: usize| corners.iter().fold(f32::MIN, |m, p| m.max(p[k])) as i32 + 1;
        for y in low(1).max(top)..high(1).min(bottom) {
            for x in low(0).max(left)..high(0).min(right) {
                let (sx, sy) = (x as f32 + 0.5, y as f32 + 0.5);
                // The share of each corner, and whether a centre on the
                // edge facing it belongs to this triangle: top and left ones.
                let mut weights = [0.0; 3];
                let inside = (0..3).all(|k| {
                    let (p, q) = (corners[(k + 1) % 3], corners[(k + 2) % 3]);
                    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                    let edge = dx * (sy - p[1]) - dy * (sx - p[0]);
                    weights[k] = edge / area;
                    edge > 0.0 || (edge == 0.0 && (dy < 0.0 || (dy == 0.0 && dx > 0.0)))
                });
                if !inside {
                    continue;
                }
                let mix = |values: [f32; 3]| values[0] * weights[0] + values[1] * weights[1] + values[2] * weights[2];
                let z = mix([a, b, c].map(|corner| corner.depth));
                let index = (y * width + x) as usize;
                if z > surface.depths[index] {
                    continue;
                }
                if command.depth() == Some(Depth::Write) {
                    surface.depths[index] = z;
                }
                let colour: [f32; 4] = core::array::from_fn(|i| mix([a, b, c].map(|corner| corner.colour[i])) / 255.0);
                let uv = [0, 1].map(|k| mix([a, b, c].map(|corner| corner.uv[k])));
                let texel = texture.map_or([255.0; 4], |texture| sample(texture, uv));
                let [r, g, b_, alpha] = core::array::from_fn(|i| (texel[i] * colour[i] + 0.5).min(255.0) as u8);
                let source = Rgba8::new(r, g, b_, alpha);
                surface.texels[index] = blend.pixel(surface.texels[index], source);
            }
        }
    };

    if let Some(draw) = command.skin() {
        let Some(pose) = list.poses().get(draw.pose as usize) else { return };
        let vertices = skin.get(draw.first as usize..(draw.first + draw.count) as usize).unwrap_or_default();
        for corners in vertices.as_chunks::<3>().0 {
            triangle(corners.map(|vertex| posed(pose, &vertex)));
        }
    } else {
        for indices in list.command_triangles(command) {
            triangle(indices.map(|i| {
                let (vertex, depth) = (list.vertices()[i as usize], list.depths()[i as usize]);
                let colour = [0, 8, 16, 24].map(|shift| ((vertex.color.0 >> shift) & 0xff) as f32);
                Corner { position: vertex.position, depth, uv: vertex.uv, colour }
            }));
        }
    }
}

/// What the GPU backend's vertex program makes of `vertex`.
fn posed(pose: &Pose, vertex: &SkinVertex) -> Corner {
    let mut rows = [[0.0f32; 4]; 3];
    for (&joint, &weight) in vertex.joints.iter().zip(&vertex.weights) {
        let Some(joint) = pose.joints.get(usize::from(joint)).filter(|_| weight > 0) else { continue };
        let weight = f32::from(weight) / 255.0;
        for (row, from) in rows.iter_mut().zip(joint) {
            for (value, &from) in row.iter_mut().zip(from) {
                *value += from * weight;
            }
        }
    }
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let [x, y, w] = rows.map(|row| dot([row[0], row[1], row[2]], vertex.position) + row[3]);
    let near = 1.0 / w;

    let normal: [f32; 3] = core::array::from_fn(|k| dot([rows[k][0], rows[k][1], rows[k][2]], vertex.normal) * pose.normal_scale[k]);
    let length = inverse_sqrt(dot(normal, normal));
    let towards = if normal[2] >= 0.0 { length } else { -length };
    let normal = normal.map(|c| c * towards);
    let light = pose.lighting;
    let lit = light.ambient + light.diffuse * dot(normal, light.direction).max(0.0);
    let edge = 1.0 - normal[2];
    let alpha = f32::from(vertex.color.alpha()) / 255.0;
    let rim = edge * edge * edge * light.rim * (1.0 - alpha);
    let channel = |value: u8| ((f32::from(value) / 255.0 * lit + rim).clamp(0.0, 1.0)) * 255.0;

    Corner {
        position: [x * near + pose.center[0], y * near + pose.center[1]],
        depth: 1.0 - pose.near_depth * near,
        uv: vertex.uv,
        colour: [channel(vertex.color.red()), channel(vertex.color.green()), channel(vertex.color.blue()), alpha * 255.0],
    }
}

/// `1 / sqrt(value)`, without the standard library: a first guess from the
/// bits of the number, refined twice.
fn inverse_sqrt(value: f32) -> f32 {
    if !(value > 0.0) {
        return 0.0;
    }
    let mut guess = f32::from_bits(0x5f37_59df - (value.to_bits() >> 1));
    for _ in 0..3 {
        guess *= 1.5 - 0.5 * value * guess * guess;
    }
    guess
}

/// The premultiplied colour at `uv`, filtered between the four nearest texels
/// and clamped to the edges.
fn sample(texture: TextureRef<'_>, uv: [f32; 2]) -> [f32; 4] {
    let x = (uv[0] * texture.width as f32 - 0.5).clamp(0.0, (texture.width - 1) as f32);
    let y = (uv[1] * texture.height as f32 - 0.5).clamp(0.0, (texture.height - 1) as f32);
    let (x0, y0) = (x as u32, y as u32);
    let (x1, y1) = ((x0 + 1).min(texture.width - 1), (y0 + 1).min(texture.height - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |x: u32, y: u32| {
        let texel = texture.pixels[(y * texture.width + x) as usize];
        match texture.encoding {
            ColorEncoding::Premultiplied => texel,
            ColorEncoding::Straight => premultiply(texel),
        }
    };
    let corners = [at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1)];
    core::array::from_fn(|i| {
        let [a, b, c, d] = corners.map(|p| ((p.0 >> (8 * i)) & 0xff) as f32);
        let top = a + (b - a) * fx;
        let bottom = c + (d - c) * fx;
        top + (bottom - top) * fy
    })
}
