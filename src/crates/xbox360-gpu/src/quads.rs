//! Triangles as the corners of a quad list, which takes four vertices for two
//! triangles where a triangle list takes six.

/// Calls `quad` with the vertex indices of each quad that draws `triangles`,
/// in their order. The chip draws a quad's corners `a b c d` as the triangles
/// `a b c` and `a c d`, so two that follow each other and share that side are
/// one quad. A triangle without such a neighbour repeats its last corner,
/// whose second half covers nothing.
pub(crate) fn quads(triangles: &[[u32; 3]], mut quad: impl FnMut([u32; 4])) {
    let mut rest = triangles.iter().peekable();
    while let Some(&[a, b, c]) = rest.next() {
        let d = match rest.next_if(|next| next[0] == a && next[1] == c) {
            Some(next) => next[2],
            None => c,
        };
        quad([a, b, c, d]);
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn all(triangles: &[[u32; 3]]) -> Vec<[u32; 4]> {
        let mut out = Vec::new();
        quads(triangles, |quad| out.push(quad));
        out
    }

    #[test]
    fn pairs_become_quads_and_strays_keep_their_triangle() {
        assert_eq!(all(&[[0, 2, 3], [0, 3, 1]]), [[0, 2, 3, 1]]);
        // A fan of three: one quad and one left over.
        assert_eq!(all(&[[0, 1, 2], [0, 2, 3], [0, 3, 4]]), [[0, 1, 2, 3], [0, 3, 4, 4]]);
        // Neighbours that do not share the diagonal stay apart.
        assert_eq!(all(&[[0, 1, 2], [2, 1, 3]]), [[0, 1, 2, 2], [2, 1, 3, 3]]);
    }
}
