// SPDX-License-Identifier: Apache-2.0

//! Task S-q-1 (S, T-S;  §3.6): the q embedding, kernel `q_embed` (root `embed`):
//! the token rows into every stream (`forward_chunk_once` `2227–2230` at `4c1df10`: the `embed`
//! dispatch, `self.xi = 0`) after the PLE rows of the call's tokens as host work (`2201–2216`:
//! `ple.embed` per row into `act.pemb`; the rows of every PLE layer's `ngram_rows`, which the
//! `q_ple` kernel matches but does not emit). The rollback and backup dispatches before the
//! embedding belong to `q_state` / `q_sync` (S-q-9, S-q-10).
//!
//! `W` ([`EmbW`]): `tok_embd` (Q8_0 or IQ4_NL as stored, any other table copied to Q8_0 at load:
//! [`token_table`]), `ple` (the PLE table, `None` without PLE).
//! Fragments: the PLE host job (calls F-q-05 `q_ple_host::embed`), the embed dispatch (seam code).

use super::q::{self, Act, Cx, Hp, Knobs, Pre, QEnc, QK, Sq, St};
use super::q_ple_host;
use crate::metal::par::host_pool;
use crate::plan::cx::{PlanLoad, Wt};
use crate::plan::frag::Frag;
use konyok_core::{Error, Result};
use konyok_ir::kernel::{Encoder, HostIo, LoadCx, Prep};
use konyok_ir::{Match, Pat, SelectCx};
use rayon::prelude::*;
use std::ops::Range;

/// `embed(tokens)`.
pub(crate) const PAT: Pat = Pat::Op {
    brick: "embed",
    args: &[Pat::Any("tokens")],
    bind: "tok_embd",
    export: false,
};

static DECL: konyok_ir::KernelDecl = q::decl(&PAT, 10);

pub(crate) static Q_EMBED: QK = QK {
    id: "q_embed",
    decl: &DECL,
    guard,
    prepare,
    emit,
};
konyok_core::register!(konyok_ir::KernelRegistry, Q_EMBED);

/// The kernel's part.
#[derive(Clone, Debug)]
pub(crate) struct EmbW {
    pub tok_embd: Wt,
    /// The shared PLE table (`per_layer_token_embd.weight`), as stored; the host reads its rows.
    pub ple: Option<Wt>,
}

/// A token table the embedding kernel reads: as stored where it can, else a Q8_0 copy.
pub(crate) fn token_table(load: &mut PlanLoad, table: &Wt) -> Result<Wt> {
    if table.ty == q::IQ4_NL {
        return Ok(table.clone());
    }
    q::rows_wt(load, "q.tok_embd", table, 0, table.rows, true)
}

/// The words of an embedding launch: the rows of `table`, `columns` values each, into `streams`.
pub(crate) fn embed_words(table: &Wt, columns: usize, streams: usize) -> Vec<u64> {
    let mut words = vec![
        columns as u64,
        table.rb as u64,
        streams as u64,
        table.rows as u64,
    ];
    if table.ty == q::IQ4_NL {
        let values = konyok_quant::ggml_tables::KVALUES_IQ4NL.map(i8::cast_unsigned);
        words.extend(values.as_chunks::<8>().0.iter().map(|&eight| u64::from_le_bytes(eight)));
    }
    words
}

fn guard(_m: &Match, _cx: &SelectCx<'_>) -> bool {
    true
}

fn prepare(m: &Match, lx: &mut LoadCx<'_>) -> Result<Prep> {
    let g = lx.g;
    let ld = q::plan_load(lx)?;
    let hp = Hp::of(ld)?;
    let a = Act::of(ld, &hp);
    let te = ld.wt(q::bound(m, "tok_embd")?, "table")?;
    let table = token_table(ld, &te)?;
    let ple = match g.nodes.iter().position(|n| n.op == "ngram_rows") {
        Some(n) if hp.ple_layer.is_some() => Some(ld.host_rows(n as u32, "table")?),
        _ => None,
    };
    let s = Sq::none(&a);
    let k = Knobs::of(ld);
    Ok(Pre(Cx {
        hp,
        l: EmbW {
            tok_embd: table,
            ple,
        },
        a,
        s,
        k,
        st: St::default(),
    })
    .prep())
}

fn frags<'a>() -> [Frag<Cx<EmbW>, QEnc<'a>>; 2] {
    [
        Frag {
            id: "ple_rows",
            emit: ple_rows,
        },
        Frag {
            id: "embed",
            emit: embed,
        },
    ]
}

/// The PLE rows of the call's rows ([`ple_rows`]), then the embedding, each once over every row.
fn emit(_m: &Match, p: &Prep, e: &mut dyn Encoder) -> Result<()> {
    let mut c = Pre::<EmbW>::of(p, e)?;
    q::run(&frags(), &mut c, &mut QEnc::new(e))
}

/// The rows of one sequence of a call.
struct Span {
    rows: Range<usize>,
    /// The tokens before the first of them that its n-grams reach (`None`: not known).
    before: Option<Vec<i32>>,
}

/// The call's sequences with the tokens before their rows. The rows' own tokens are not known yet
/// in a call encoded ahead.
fn spans(hp: &Hp, e: &mut dyn Encoder) -> Result<Vec<Span>> {
    let reach = hp.ple_ngram.saturating_sub(1);
    let before = |tokens: &[u32], first: usize| {
        let known = tokens.get(first.saturating_sub(reach)..first)?;
        Some(known.iter().map(|&token| token as i32).collect())
    };
    let sequences = e.seqs().to_vec();
    if sequences.is_empty() {
        let (rows, first) = (0..e.step().nt, e.step().p0);
        let before = before(e.history(), first);
        return Ok(vec![Span { rows, before }]);
    }
    let mut spans = Vec::with_capacity(sequences.len());
    for (place, sequence) in sequences.into_iter().enumerate() {
        e.focus(Some(place))?;
        let before = before(e.history(), sequence.pos0);
        let rows = sequence.rows;
        spans.push(Span { rows, before });
    }
    e.focus(None)?;
    Ok(spans)
}

/// The tokens the rows of one sequence of a call hash.
#[derive(Debug, PartialEq)]
struct Hashed {
    rows: Range<usize>,
    /// Where in `tokens` the first of them stands.
    first: usize,
    tokens: Vec<i32>,
}

/// The tokens of every span: those before its rows, then its own out of `tokens`, the call's `i32`s.
fn row_tokens(spans: Vec<Span>, tokens: &[u8]) -> Result<Vec<Hashed>> {
    let (tokens, _) = tokens.as_chunks::<4>();
    let of_span = |span: Span| {
        let missing = || Error::Internal("q_embed: the call's tokens are not known".into());
        let mut known = span.before.ok_or_else(missing)?;
        let first = known.len();
        let own = tokens.get(span.rows.clone()).ok_or_else(missing)?;
        known.extend(own.iter().map(|token| i32::from_le_bytes(*token)));
        Ok(Hashed {
            rows: span.rows,
            first,
            tokens: known,
        })
    };
    spans.into_iter().map(of_span).collect()
}

/// Rows of a call one thread makes: enough to be worth a thread, few enough that rows of the table
/// that are not in memory yet are read side by side.
const ROWS_PER_JOB: usize = 8;

/// `2201–2216`: the PLE rows of the call's rows (`act.pemb [nt][n]`), made on the host when the call
/// starts ([`Encoder::at_start`]): only the table's rows that the tokens name are read.
fn ple_rows(c: &mut Cx<EmbW>, e: &mut QEnc<'_>) -> Result<()> {
    let Some(table) = c.l.ple.clone() else {
        return Ok(());
    };
    let (hp, rows) = (c.hp.clone(), c.st.nt);
    let (tokens, out) = (c.a.toks.clone(), c.a.pemb.clone());
    let spans = spans(&hp, &mut *e.e)?;
    let uses = [table.buf.clone(), tokens.clone(), out.clone()];
    let job = move |io: &mut dyn HostIo| {
        let sequences = row_tokens(spans, io.bytes(tokens.0))?;
        let mut places = vec![(0, 0); rows];
        for (place, sequence) in sequences.iter().enumerate() {
            for (index, row) in sequence.rows.clone().enumerate() {
                places[row] = (place, sequence.first + index);
            }
        }
        let width = hp.n_embd;
        let mut made = vec![0f32; rows * width];
        let stored = &*io.bytes(table.buf.0);
        let make = |(places, out): (&[(usize, usize)], &mut [f32])| {
            let rows = places.iter().zip(out.chunks_mut(width));
            for (&(place, at), out) in rows {
                q_ple_host::embed(&hp, &table, stored, &sequences[place].tokens, at, out)?;
            }
            Ok(())
        };
        if rows > ROWS_PER_JOB {
            let jobs = places
                .par_chunks(ROWS_PER_JOB)
                .zip(made.par_chunks_mut(ROWS_PER_JOB * width));
            host_pool().install(|| jobs.map(make).collect::<Result<()>>())?;
        } else {
            make((&places, &mut made))?;
        }
        let (out, _) = io.bytes(out.0).as_chunks_mut::<4>();
        let out = out
            .get_mut(..made.len())
            .ok_or_else(|| Error::Internal("q_embed: pemb smaller than the rows".into()))?;
        for (to, value) in out.iter_mut().zip(&made) {
            *to = value.to_le_bytes();
        }
        Ok(())
    };
    e.at_start(&uses, Box::new(job))
}

/// `2227–2230`: the embedding into every stream (`xs[0]`, `xi = 0`).
fn embed(c: &mut Cx<EmbW>, e: &mut QEnc<'_>) -> Result<()> {
    let (n, hc, nt) = (c.hp.n_embd, c.hp.hc, c.st.nt);
    let p = e.pso("q_embed")?;
    e.set_xi(0);
    let (te, tk, x) = (c.l.tok_embd.clone(), c.a.toks.clone(), c.a.xs[0].clone());
    e.dispatch(
        "embed",
        &p,
        &[&te.buf, &tk, &x],
        &embed_words(&te, n, hc),
        (n.div_ceil(256), nt, 1),
        256,
    );
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::plan::device::class_of;
    use konyok_ir::kernel::{BufRef, HostJob, Launch, PsoId, StepCx};
    use konyok_ir::ty::SeqRows;

    /// An encoder that only knows the call's sequences and their tokens.
    struct Histories {
        step: StepCx,
        seqs: Vec<SeqRows>,
        tokens: Vec<Vec<u32>>,
        focused: Option<usize>,
        registers: [u64; 6],
    }

    impl Encoder for Histories {
        fn step(&self) -> &StepCx {
            &self.step
        }
        fn pso(&mut self, _entry: &str) -> Result<PsoId> {
            Ok(0)
        }
        fn pso_src(&mut self, _entry: &str, _src: &str) -> Result<PsoId> {
            Ok(0)
        }
        fn launch(&mut self, _launch: Launch) {}
        fn write(&mut self, _to: BufRef, _bytes: &[u8]) -> Result<()> {
            Ok(())
        }
        fn commit(&mut self) {}
        fn barrier(&mut self) {}
        fn wait(&mut self, _event: u8, _value: u64) {}
        fn signal(&mut self, _event: u8, _value: u64) {}
        fn host(&mut self, _job: HostJob) -> Result<()> {
            Ok(())
        }
        fn regs(&mut self, _key: &'static str) -> &mut [u64; 6] {
            &mut self.registers
        }
        fn tap(&mut self, _: &str, _: i32, _: BufRef, _: usize, _: usize) -> Result<()> {
            Ok(())
        }
        fn history(&self) -> &[u32] {
            &self.tokens[self.focused.unwrap_or(0)]
        }
        fn seqs(&self) -> &[SeqRows] {
            &self.seqs
        }
        fn focus(&mut self, place: Option<usize>) -> Result<()> {
            self.focused = place;
            Ok(())
        }
    }

    fn encoder(tokens: &[&[u32]], rows: &[usize]) -> Histories {
        let mut first = 0;
        let seqs = tokens
            .iter()
            .zip(rows)
            .enumerate()
            .map(|(slot, (known, &count))| {
                first += count;
                SeqRows {
                    rows: first - count..first,
                    pos0: known.len() - count,
                    slot,
                    shift: 0,
                }
            })
            .collect();
        Histories {
            step: StepCx {
                class: class_of(first, false),
                nt: first,
                p0: 0,
                max_t: 64,
                max_ctx: 4096,
                want: Default::default(),
                sampling: Default::default(),
                drafts: false,
                fast: false,
                pipe: None,
                prefix: "",
            },
            seqs,
            tokens: tokens.iter().map(|known| known.to_vec()).collect(),
            focused: None,
            registers: [0; 6],
        }
    }

    fn shape() -> Hp {
        Hp {
            n_embd: 4 * 32,
            ple_ngram: 3,
            ple_per_gram: 2,
            ple_dim: 32,
            ple_eos: 2,
            ple_mult: vec![0x9e37_79b9_7f4a_7c15, 1_000_003, 998_244_353],
            ple_off: vec![0, 11, 23, 37],
            ple_vocab: vec![11, 12, 14, 13],
            ..Hp::default()
        }
    }

    /// Every row hashes its own sequence's tokens, whichever are known when the call is encoded.
    #[test]
    fn rows_follow_each_sequence() {
        let hp = shape();
        let known: [&[u32]; 3] = [&[5, 9, 2, 7], &[8], &[4, 2, 6, 6, 3]];
        let mut encoder = encoder(&known, &[2, 1, 3]);
        for (sequence, tokens) in encoder.seqs.iter().zip(&mut encoder.tokens) {
            tokens[sequence.pos0..].fill(0);
        }
        let spans = spans(&hp, &mut encoder).unwrap();
        assert_eq!(encoder.focused, None);
        let own = [2i32, 7, 8, 6, 6, 3];
        let bytes: Vec<u8> = own.iter().flat_map(|token| token.to_le_bytes()).collect();
        let rows = row_tokens(spans, &bytes).unwrap();
        let want = [
            (0..2, 2, vec![5, 9, 2, 7]),
            (2..3, 0, vec![8]),
            (3..6, 2, vec![4, 2, 6, 6, 3]),
        ]
        .map(|(rows, first, tokens)| Hashed {
            rows,
            first,
            tokens,
        });
        assert_eq!(rows, want);
    }

    /// Tokens before a sequence's rows that the encoder does not know are an error, not zeros.
    #[test]
    fn a_short_history_is_refused() {
        let mut encoder = encoder(&[&[5, 9], &[8, 8, 1]], &[1, 1]);
        encoder.tokens[1].truncate(1);
        let spans = spans(&shape(), &mut encoder).unwrap();
        assert!(row_tokens(spans, &[0; 8]).is_err());
    }
}
