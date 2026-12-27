// SPDX-License-Identifier: Apache-2.0

//! Task W2-02 (H): slot assignment.

use super::Arena;

/// W2-02. Per value (part 0; part 1 stays `u32::MAX`), in value order: the lowest slot of the
/// same `key` whose values all end before this one starts (`live`, inclusive ranges), else a
/// new slot. A slot's bytes are the largest of its values' `bytes`.
pub fn colour(key: &[u64], bytes: &[u64], live: &[(u32, u32)]) -> Arena {
    colour_tied(key, bytes, live, &[])
}

/// The group root of `i` (path halving).
fn root(up: &mut [usize], mut i: usize) -> usize {
    while up[i] != i {
        up[i] = up[up[i]];
        i = up[i];
    }
    i
}

/// [`colour`] with in-place writers: `tie[i] = Some(j)` puts value `i` in the slot of value `j`
/// (one buffer is the input and the output of a kernel that writes its stream in place, e.g.
/// the ds `ngram_gate`). Tied values form one group, coloured as one value: the key of its
/// first member, the union of the members' ranges, the largest of their bytes; the group is
/// placed when its first member (in value order) comes. A missing or out-of-range entry ties
/// nothing; with no ties this is [`colour`].
pub fn colour_tied(
    key: &[u64],
    bytes: &[u64],
    live: &[(u32, u32)],
    tie: &[Option<usize>],
) -> Arena {
    let n = key.len().min(bytes.len()).min(live.len());
    let mut up: Vec<usize> = (0..n).collect();
    for (i, t) in tie.iter().enumerate().take(n) {
        if let Some(j) = t.filter(|&j| j < n) {
            let (a, b) = (root(&mut up, i), root(&mut up, j));
            up[a.max(b)] = a.min(b);
        }
    }
    let mut grp: Vec<Option<(u32, u32, u64)>> = vec![None; n];
    for i in 0..n {
        let r = root(&mut up, i);
        let (s, e) = live[i];
        let g = grp[r].get_or_insert((s, e, bytes[i]));
        *g = (g.0.min(s), g.1.max(e), g.2.max(bytes[i]));
    }
    let mut slots: Vec<(u64, u32, u64)> = Vec::new();
    let mut of_grp: Vec<Option<usize>> = vec![None; n];
    let mut a = Arena::default();
    for i in 0..n {
        let r = root(&mut up, i);
        let slot = match of_grp[r] {
            Some(x) => x,
            None => {
                let (k, (s, e, b)) = (key[r], grp[r].unwrap_or((live[i].0, live[i].1, bytes[i])));
                let x = match slots.iter().position(|&(sk, end, _)| sk == k && end < s) {
                    Some(x) => {
                        slots[x].1 = e;
                        slots[x].2 = slots[x].2.max(b);
                        x
                    }
                    None => {
                        slots.push((k, e, b));
                        slots.len() - 1
                    }
                };
                of_grp[r] = Some(x);
                x
            }
        };
        a.slot.push([slot as u32, u32::MAX]);
    }
    a.bytes = slots.into_iter().map(|(_, _, b)| b).collect();
    a
}
