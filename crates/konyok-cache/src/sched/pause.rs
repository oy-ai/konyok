// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Pausing a running request of a device whose slots share a pool. A request that needs more
//! positions than are free makes the youngest one give its own back: the sequence is copied to
//! host memory, within the prompt cache's budget and grant, or, when it does not fit there, runs
//! again later. The oldest request always goes on, so every one ends; a paused one keeps its
//! slot and comes back before a new request starts.

use super::{DevSlot, Event, Scheduler, lock_device};
use crate::device::Live;

use crate::keys::Key;
use crate::slots::SlotId;
use crate::snap::Aside;
use konyok_core::{Error, ErrorKind, Result, guard};
use konyok_graph::DeviceDecode;
use std::sync::Mutex;

/// Positions one decode round of a request may add: its token and the most drafts after it.
const ROUND: usize = 65;
/// Positions a paused request comes back with, beyond its own, so that it runs for a while.
const HEADROOM: usize = 1024;

/// Where the sequence of a request on a slot is.
#[derive(Default)]
pub(super) enum Place {
    /// On the device.
    #[default]
    Device,
    /// The request is paused: nothing of it is on the device.
    Away(Kept),
    /// On the device up to where the slot stands; the positions after that run again first.
    Behind(Kept),
}

/// What a paused request needs to go on.
pub(super) struct Kept {
    /// Positions the sequence had.
    pos: usize,
    /// ... and what they held.
    keys: Vec<Key>,
    copy: Option<Aside>,
}

impl Place {
    /// The positions of a request that is paused.
    pub(super) fn away(&self) -> Option<usize> {
        match self {
            Place::Away(kept) => Some(kept.pos),
            _ => None,
        }
    }

    /// The positions a request had whose sequence is not back to them yet.
    pub(super) fn behind(&self) -> Option<usize> {
        match self {
            Place::Behind(kept) => Some(kept.pos),
            _ => None,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Place::Away(kept) => kept.copy.as_ref().map_or(0, Aside::bytes),
            _ => 0,
        }
    }
}

/// The selected slot's sequence leaves the device.
fn put_away(
    device: &mut dyn DeviceDecode,
    slot: usize,
    d: &mut DevSlot,
    live: &mut Live,
    copy: impl FnOnce(&mut dyn DeviceDecode) -> Option<Aside>,
) {
    let mut kept = match std::mem::take(&mut d.place) {
        Place::Device => Kept {
            pos: device.pos(),
            keys: std::mem::take(&mut live.keys),
            copy: None,
        },
        Place::Behind(kept) | Place::Away(kept) => kept,
    };
    kept.copy = copy(device);
    device.truncate(0);
    device.set_idle(slot, true);
    d.place = Place::Away(kept);
}

/// The request goes on on the selected slot, which has room for it.
fn put_back(device: &mut dyn DeviceDecode, d: &mut DevSlot, live: &mut Live, mut kept: Kept) {
    device.will_draft(false);
    d.drafts = false;
    if let Some(copy) = kept.copy.take()
        && let Err(e) = copy.load(device)
    {
        eprintln!("konyok-cache: a paused request runs again from its start: {e}");
        device.truncate(0);
    }
    d.place = if device.pos() == kept.pos {
        live.keys = kept.keys;
        Place::Device
    } else {
        Place::Behind(kept)
    };
}

impl Scheduler {
    /// Slots whose request is paused (`away`) or on the device, the oldest request first.
    fn by_age(&self, away: bool) -> Vec<usize> {
        let mut slots: Vec<(u64, usize)> = self
            .dslots
            .iter()
            .enumerate()
            .filter_map(|(i, d)| d.as_ref().map(|d| (d, i)))
            .filter(|(d, _)| d.place.away().is_some() == away)
            .map(|(d, i)| (d.turn, i))
            .collect();
        slots.sort_unstable();
        slots.into_iter().map(|(_, i)| i).collect()
    }

    /// The running request that is paused when an older one needs room: the youngest.
    fn victim(&self) -> Option<usize> {
        self.by_age(false).last().copied()
    }

    /// The paused request that comes back next: the oldest.
    fn next_paused(&self) -> Option<usize> {
        self.by_age(true).first().copied()
    }

    /// Whether a new request may start now: not while one is paused.
    pub(super) fn may_start(&self) -> bool {
        self.next_paused().is_none()
    }

    /// Every decoding request gets the positions of its next round, the oldest first; for one
    /// that finds none, the youngest is paused until it does.
    pub(super) fn make_room(
        &mut self,
        dev: &Mutex<Box<dyn DeviceDecode>>,
        events: &mut Vec<Event>,
    ) {
        for i in self.by_age(false) {
            while let Some(d) = self.dslots[i].as_ref().filter(|d| d.needs_room()) {
                let room = guard::catch("device rows", || {
                    let mut device = lock_device(dev)?;
                    device.select(i)?;
                    let pos = device.pos();
                    device.claim(pos + d.run.room(pos).min(ROUND))
                });
                match (room, self.victim()) {
                    (Ok(false), Some(youngest)) => self.pause(dev, youngest, events),
                    (Ok(_), _) => break,
                    (Err(error), _) => self.fail(dev, i, error, events),
                }
            }
        }
    }

    fn pause(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize, events: &mut Vec<Event>) {
        let held: usize = self.dslots.iter().flatten().map(|d| d.place.bytes()).sum();
        let Some(d) = self.dslots[slot].as_mut() else {
            return;
        };
        let (live, store) = (&mut self.device[slot], &mut self.parked);
        let done = guard::catch("pause", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            put_away(device.as_mut(), slot, d, live, |device| {
                store.set_aside(device, held)
            });
            Ok(())
        });
        self.freed = false;
        match done {
            Ok(()) => tracing::info!(request = d.req.id, "paused: the slots' pool is full"),
            Err(error) => self.fail(dev, slot, error, events),
        }
    }

    /// Paused requests come back when a request ended since the last try or nothing else runs.
    pub(super) fn resume_paused(
        &mut self,
        dev: &Mutex<Box<dyn DeviceDecode>>,
        events: &mut Vec<Event>,
    ) {
        while let Some(i) = self.next_paused() {
            let alone = self.by_age(false).is_empty();
            if !alone && !self.freed {
                return;
            }
            let room = self
                .room_to_resume(dev, i, HEADROOM)
                .or_else(|error| match error.kind() {
                    ErrorKind::OutOfMemory => self.room_to_resume(dev, i, 1),
                    _ => Err(error),
                });
            let back = match room {
                Ok(true) => self.resume(dev, i),
                Ok(false) if !alone => {
                    self.freed = false;
                    return;
                }
                Ok(false) => Err(Error::Internal("no room, and nothing runs".into())),
                Err(error) => Err(error),
            };
            if let Err(error) = back {
                self.fail(dev, i, error, events);
            }
        }
    }

    /// Whether the pool has the positions of the paused request on `slot` and `more`; the slot is
    /// then the request's again.
    fn room_to_resume(
        &self,
        dev: &Mutex<Box<dyn DeviceDecode>>,
        slot: usize,
        more: usize,
    ) -> Result<bool> {
        let Some(d) = self.dslots[slot].as_ref() else {
            return Ok(false);
        };
        let at = d.place.away().unwrap_or(0).max(d.req.prompt.len());
        let need = at + d.run.room(at).min(more);
        guard::catch("resume", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            device.set_idle(slot, false);
            let room = device.claim(need);
            if !matches!(room, Ok(true)) {
                device.set_idle(slot, true);
            }
            room
        })
    }

    fn resume(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) -> Result<()> {
        let Some(d) = self.dslots[slot].as_mut() else {
            return Ok(());
        };
        let live = &mut self.device[slot];
        guard::catch("resume", || {
            let mut device = lock_device(dev)?;
            device.select(slot)?;
            if let Place::Away(kept) = std::mem::take(&mut d.place) {
                put_back(device.as_mut(), d, live, kept);
            }
            Ok(())
        })
    }

    /// The request on `slot` ends with `error`, and its sequence is gone.
    fn fail(
        &mut self,
        dev: &Mutex<Box<dyn DeviceDecode>>,
        slot: usize,
        error: Error,
        events: &mut Vec<Event>,
    ) {
        if let Some(d) = self.dslots[slot].take() {
            self.empty_slot(dev, slot);
            d.end(SlotId(slot as u32), Err(error), events);
        }
    }

    /// Nothing is on `slot` any more.
    pub(super) fn empty_slot(&mut self, dev: &Mutex<Box<dyn DeviceDecode>>, slot: usize) {
        self.device[slot].keys.clear();
        if let Ok(mut device) = dev.lock()
            && device.select(slot).is_ok()
        {
            device.truncate(0);
        }
        self.release(dev, slot);
    }
}

/// One call of the positions `d` had before its pause; after the last the request goes on.
pub(super) fn catch_up(
    dev: &Mutex<Box<dyn DeviceDecode>>,
    slot: usize,
    d: &mut DevSlot,
    live: &mut Live,
) -> Result<()> {
    let Place::Behind(kept) = &mut d.place else {
        return Ok(());
    };
    let run = &d.run;
    let back = guard::catch("device request", || {
        let mut device = lock_device(dev)?;
        device.select(slot)?;
        run.run_again(device.as_mut(), kept.pos)?;
        Ok(device.pos() >= kept.pos)
    })?;
    if back {
        live.keys = std::mem::take(&mut kept.keys);
        d.place = Place::Device;
    }
    Ok(())
}
