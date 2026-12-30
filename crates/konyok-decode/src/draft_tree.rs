// SPDX-License-Identifier: Apache-2.0

//! Choosing a tree of draft guesses: a chain of drafts ends at the first wrong guess, while a tree
//! keeps the close seconds as well. [`best_tree`] picks the `rows` most likely guesses over the
//! levels of a draft, each row standing under the path that is most likely so far.

use konyok_tokenizer::TokenId;

/// One guess: its token and how likely it is, given that its parent is right.
#[derive(Debug, Clone, Copy)]
pub struct Guess {
    pub token: TokenId,
    pub chance: f32,
}

/// One row of the tree. `parent` is the index of an earlier row, or `None` for a guess after the
/// last written token.
#[derive(Debug, Clone, Copy)]
pub struct Node {
    pub token: TokenId,
    pub parent: Option<usize>,
    pub depth: usize,
    pub chance: f64,
}

/// A guess offered for a row: the token, how likely the whole path down to it is, and where the
/// guess stands (depth, parent row, position in its level).
#[derive(Debug, Clone, Copy)]
struct Candidate {
    token: TokenId,
    chance: f64,
    depth: usize,
    parent: Option<usize>,
    guess: usize,
}

/// The chance of a guess when it may be taken: finite and above 0, capped at 1.
fn usable_chance(chance: f32) -> Option<f64> {
    let chance = f64::from(chance);
    if !chance.is_finite() || chance <= 0.0 {
        None
    } else {
        Some(chance.min(1.0))
    }
}

/// True when `candidate` beats `best`: a higher chance, then a smaller depth, then an earlier
/// parent, then an earlier guess in its level.
fn beats(candidate: &Candidate, best: &Candidate) -> bool {
    if candidate.chance != best.chance {
        return candidate.chance > best.chance;
    }
    if candidate.depth != best.depth {
        return candidate.depth < best.depth;
    }
    if candidate.parent != best.parent {
        return candidate.parent < best.parent;
    }
    candidate.guess < best.guess
}

/// Offers every guess of `level` under the parent row `parent` (or after the last written token
/// when `parent` is `None`), keeping the best candidate seen so far. `base` is the chance of the
/// path above the level (1.0 at depth 0). Guesses already taken, or whose token already stands
/// under this parent, are left out.
fn offer(
    level: &[Guess],
    parent: Option<usize>,
    depth: usize,
    base: f64,
    taken_rows: &[(Option<usize>, usize)],
    mut best: Option<Candidate>,
) -> Option<Candidate> {
    let mut seen: Vec<TokenId> = Vec::new();
    for (index, guess) in level.iter().enumerate() {
        let Some(chance) = usable_chance(guess.chance) else {
            continue;
        };
        if seen.contains(&guess.token) {
            continue;
        }
        seen.push(guess.token);
        if taken_rows.contains(&(parent, index)) {
            continue;
        }
        let candidate = Candidate {
            token: guess.token,
            chance: base * chance,
            depth,
            parent,
            guess: index,
        };
        best = Some(best.map_or(candidate, |previous| {
            if beats(&candidate, &previous) {
                candidate
            } else {
                previous
            }
        }));
    }
    best
}

/// The `rows` most likely guesses as a tree. `levels[d]` are the guesses for depth `d`.
///
/// A node's chance is the product of the guess chances from the first level down to it (`f64`);
/// the most likely node whose parent is taken (or that stands at depth 0) is taken first, until
/// `rows` nodes stand or none is left. Every guess of `levels[d + 1]` can follow every taken node
/// of depth `d`. A guess whose chance is not finite or not above 0 is never taken, a chance above
/// 1 counts as 1, and the same token twice under one parent counts once (only the first). Nodes
/// come back in the order in which they were taken, so a parent always stands before its
/// children.
///
/// # Examples
///
/// ```
/// use konyok_decode::draft_tree::{Guess, best_tree};
/// let levels = vec![
///     vec![Guess { token: 10, chance: 0.9 }],
///     vec![Guess { token: 11, chance: 0.8 }],
/// ];
/// let tree = best_tree(&levels, 2);
/// assert_eq!(
///     tree.iter()
///         .map(|node| (node.token, node.parent, node.depth))
///         .collect::<Vec<_>>(),
///     vec![(10, None, 0), (11, Some(0), 1)]
/// );
/// ```
pub fn best_tree(levels: &[Vec<Guess>], rows: usize) -> Vec<Node> {
    let mut taken: Vec<Node> = Vec::new();
    let mut taken_rows: Vec<(Option<usize>, usize)> = Vec::new();
    while taken.len() < rows {
        let mut best: Option<Candidate> = None;
        if let Some(first) = levels.first() {
            best = offer(first, None, 0, 1.0, &taken_rows, None);
        }
        for (parent, node) in taken.iter().enumerate() {
            let depth = node.depth + 1;
            if let Some(level) = levels.get(depth) {
                best = offer(level, Some(parent), depth, node.chance, &taken_rows, best);
            }
        }
        let Some(chosen) = best else {
            break;
        };
        taken_rows.push((chosen.parent, chosen.guess));
        taken.push(Node {
            token: chosen.token,
            parent: chosen.parent,
            depth: chosen.depth,
            chance: chosen.chance,
        });
    }
    taken
}
