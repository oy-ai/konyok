// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Agent conversations whose states go to disk: after a restart of the model every conversation
//! goes on from its own file with the tokens of a fresh model, and a file that does not fit, is
//! damaged or belongs to another conversation is not used.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::panic)]

use crate::{agents, m3, twin};

use agents::{DeviceLm, follow_up, last_chunk, message, request, results, scheduler_with};
use konyok_cache::persist::DiskOpts;
use konyok_cache::{
    PromptCacheConfig, PromptCacheStats, Scheduler, SeqRequest, StepReport, Unlimited,
};
use konyok_exec::plan::run::PlanModel;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const CHUNK: usize = 64;
const CONTEXT: usize = 8192;
/// A first prompt every conversation shares.
const SYSTEM: usize = 1100;
const LIMIT: Duration = Duration::from_secs(60);

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let path = konyok_testkit::tiny::temp_root()
            .join(format!("konyok-disk-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        Folder(path)
    }
    fn files(&self) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|kind| kind == "hhpc"))
            .collect();
        files.sort();
        files
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn disk(dir: &Path) -> DiskOpts {
    DiskOpts {
        dir: dir.to_path_buf(),
        identity: "q4-t8 twin".into(),
        budget: 1 << 30,
        free_floor: 0,
        min_tokens: 0,
    }
}

/// One load of the model, with its scheduler.
struct Loaded {
    lm: DeviceLm,
    scheduler: Scheduler,
}

impl Loaded {
    fn new(slots: usize, disk: Option<DiskOpts>) -> Loaded {
        let row = m3::row("q4-t8");
        let mut model = PlanModel::header(row.r.clone(), row.src.clone(), CHUNK, CONTEXT).unwrap();
        if slots > 1 {
            model.with_slots(slots, slots * CONTEXT, 16).unwrap();
        }
        let lm = DeviceLm::new(twin::on_twin(model, &Default::default()));
        let scheduler = scheduler_with(
            &lm,
            PromptCacheConfig {
                disk,
                ..PromptCacheConfig::default()
            },
            Arc::new(Unlimited),
        );
        Loaded { lm, scheduler }
    }
    /// The reply to `prompt` and how many of its positions were reused.
    fn ask(&mut self, prompt: &[u32]) -> (Vec<u32>, usize) {
        self.scheduler.submit(request(7, prompt.to_vec())).unwrap();
        let reports = self.scheduler.run_until_idle(&self.lm, 10_000).unwrap();
        results(&reports)[&7].clone()
    }
    fn stats(&self) -> PromptCacheStats {
        self.scheduler.status().prompt_cache
    }
    /// Unload the model as the server does; the files written for it.
    fn unload(mut self) -> usize {
        self.scheduler.persist_all(&self.lm, LIMIT)
    }
}

fn cold(prompt: &[u32]) -> Vec<u32> {
    Loaded::new(1, None).ask(prompt).0
}

fn first_prompts(count: u32) -> Vec<Vec<u32>> {
    (0..count)
        .map(|of| [message(1, SYSTEM), message(50 + of, 120 + 17 * of as usize)].concat())
        .collect()
}

/// Five conversations on one or three slots, so the others wait in memory, over three loads. One
/// slot takes prompts that differ in their last few hundred tokens for one conversation, so they
/// differ in more.
#[test]
fn every_conversation_goes_on_after_a_restart() {
    let folder = Folder::new("restart");
    for slots in [1, 3] {
        let mut prompts = first_prompts(5);
        for (of, prompt) in prompts.iter_mut().enumerate() {
            prompt.extend(message(90 + of as u32, 700));
        }
        let mut before = vec![0; prompts.len()];
        for turn in 0..3 {
            let mut loaded = Loaded::new(slots, Some(disk(&folder.0.join(slots.to_string()))));
            for (of, prompt) in prompts.iter_mut().enumerate() {
                let (reply, cached) = loaded.ask(prompt);
                assert_eq!(reply, cold(prompt), "{slots} slots, {of}, turn {turn}");
                if slots > 1 || turn > 0 {
                    assert_eq!(cached, before[of], "{slots} slots, {of}, turn {turn}");
                }
                before[of] = last_chunk(prompt, CHUNK);
                *prompt = follow_up(prompt, &reply, of as u32, turn);
            }
            let stats = loaded.stats();
            assert_eq!(stats.disk_hits, if turn == 0 { 0 } else { 5 }, "{stats:?}");
            assert!(loaded.unload() > 0);
        }
    }
}

/// What a turn writes is what it adds, whatever its conversation has already.
#[test]
fn a_turn_writes_its_new_rows_and_one_state() {
    let folder = Folder::new("append");
    let mut prompt = message(1, 4000);
    let mut written = Vec::new();
    for turn in 0..4 {
        let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
        let (reply, cached) = loaded.ask(&prompt);
        assert_eq!((reply.clone(), cached > 0), (cold(&prompt), turn > 0));
        loaded.scheduler.persist_all(&loaded.lm, LIMIT);
        written.push(loaded.stats().disk_written.0);
        assert!(loaded.stats().disk_written_today.0 >= written.iter().sum());
        prompt = [prompt, reply, message(2 + turn, 300)].concat();
    }
    let state = std::fs::metadata(folder.files()[0].join("state-3"))
        .unwrap()
        .len();
    for turn in &written[1..] {
        let rows = turn - state;
        assert!(
            rows * 8 < written[0] - state,
            "{written:?}, a state of {state}"
        );
    }
    assert_eq!(folder.files().len(), 1);
}

/// A request that goes on from files waits for them while the other slot generates.
#[test]
fn other_slots_go_on_while_files_are_read() {
    let folder = Folder::new("ahead");
    let prompts = first_prompts(2);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let (reply, _) = loaded.ask(&prompts[0]);
    assert_eq!(loaded.unload(), 1);
    let next = follow_up(&prompts[0], &reply, 0, 0);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let other = SeqRequest {
        max_tokens: 200,
        ..request(8, prompts[1].clone())
    };
    loaded.scheduler.submit(other).unwrap();
    let mut reports = Vec::new();
    let tokens = |reports: &[StepReport]| results(reports).get(&8).map_or(0, |of| of.0.len());
    while tokens(&reports) == 0 {
        reports.push(loaded.scheduler.step(&loaded.lm).unwrap());
    }
    loaded.scheduler.submit(request(7, next.clone())).unwrap();
    let before = tokens(&reports);
    reports.push(loaded.scheduler.step(&loaded.lm).unwrap());
    assert!(tokens(&reports) > before, "the other slot went on");
    assert_eq!(loaded.scheduler.status().queued, 1);
    reports.extend(loaded.scheduler.run_until_idle(&loaded.lm, 10_000).unwrap());
    let done = results(&reports);
    let reused = last_chunk(&prompts[0], CHUNK);
    assert_eq!(done[&7], (cold(&next), reused));
    assert_eq!(done[&8].0[..reply.len()], cold(&prompts[1]));
    assert_eq!(done[&8].0.len(), 200);
}

#[test]
fn an_idle_model_writes_each_state_once() {
    let folder = Folder::new("idle");
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let prompts = first_prompts(3);
    for prompt in &prompts {
        loaded.ask(prompt);
    }
    let settle = |loaded: &mut Loaded| {
        loaded.scheduler.persist_all(&loaded.lm, LIMIT);
        loaded.stats()
    };
    let stats = settle(&mut loaded);
    assert_eq!((stats.disk_entries, folder.files().len()), (3, 3));
    assert!(stats.disk_written.0 > 0 && stats.disk_write_errors == 0);
    assert_eq!(settle(&mut loaded), stats, "nothing new to write");
    let next = [prompts[2].clone(), message(9, 300)].concat();
    loaded.ask(&next);
    let stats = settle(&mut loaded);
    assert_eq!(stats.disk_entries, 3, "the next turn replaces the last one");
    assert_eq!(loaded.unload(), 0);
    assert_eq!(folder.files().len(), 3);
}

/// A prompt that only starts alike goes on behind the common part, here of a prompt that was
/// cancelled there, and the files stay their conversations'.
#[test]
fn a_file_lends_what_two_conversations_share() {
    let folder = Folder::new("isolation");
    let prompts = first_prompts(3);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    loaded.ask(&prompts[0]);
    let long = [prompts[1].clone(), message(70, 900)].concat();
    loaded.scheduler.submit(request(8, long.clone())).unwrap();
    for _ in 0..SYSTEM / CHUNK {
        loaded.scheduler.step(&loaded.lm).unwrap();
    }
    assert!(loaded.scheduler.cancel(8));
    loaded.scheduler.run_until_idle(&loaded.lm, 10).unwrap();
    loaded.unload();
    assert_eq!(folder.files().len(), 2);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let shared = SYSTEM / CHUNK * CHUNK;
    assert_eq!(loaded.ask(&prompts[2]), (cold(&prompts[2]), shared));
    assert_eq!(loaded.stats().disk_entries, 2);
    let (reply, cached) = loaded.ask(&long);
    assert_eq!(reply, cold(&long));
    assert!((1024..=SYSTEM).contains(&cached), "{cached}");
}

#[test]
fn files_of_another_model_or_build_are_not_used() {
    let folder = Folder::new("ident");
    let prompt = &first_prompts(1)[0];
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    loaded.ask(prompt);
    assert_eq!(loaded.unload(), 1);
    let other = DiskOpts {
        identity: "q4-t8 twin, another build".into(),
        ..disk(&folder.0)
    };
    let mut loaded = Loaded::new(2, Some(other));
    assert_eq!(loaded.ask(prompt), (cold(prompt), 0));
    assert_eq!(loaded.stats().disk_entries, 0);
}

#[test]
fn damaged_files_cost_a_prefill_only() {
    let folder = Folder::new("damage");
    let prompt = &first_prompts(1)[0];
    type Damage = fn(&mut Vec<u8>);
    let damages: [(&str, Damage, u64); 6] = [
        ("rows", |bytes| *bytes.last_mut().unwrap() ^= 1, 1),
        ("state-0", |bytes| *bytes.last_mut().unwrap() ^= 1, 1),
        ("rows", |bytes| bytes.truncate(bytes.len() / 2), 0),
        ("state-0", Vec::clear, 0),
        ("index", |bytes| bytes[30] ^= 1, 0),
        ("index", Vec::clear, 0),
    ];
    for (at, (name, damage, refused)) in damages.into_iter().enumerate() {
        let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
        loaded.ask(prompt);
        assert_eq!(loaded.unload(), 1, "damage {at}");
        let file = folder.files()[0].join(name);
        let mut bytes = std::fs::read(&file).unwrap();
        damage(&mut bytes);
        std::fs::write(file, bytes).unwrap();
        let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
        assert_eq!(loaded.ask(prompt), (cold(prompt), 0), "damage {at}");
        let stats = loaded.stats();
        assert_eq!(stats.refused.get("restore").copied().unwrap_or(0), refused);
        drop(loaded);
        assert!(folder.files().is_empty(), "damage {at}");
    }
}

/// Room for three files: a restart keeps the order of use.
#[test]
fn the_least_recently_used_files_go_first() {
    let folder = Folder::new("budget");
    let prompts = first_prompts(4);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    for prompt in &prompts[..3] {
        loaded.ask(prompt);
        std::thread::sleep(Duration::from_millis(5));
        loaded.scheduler.persist_all(&loaded.lm, LIMIT);
    }
    drop(loaded);
    let longest = folder
        .files()
        .iter()
        .map(|folder| {
            std::fs::read_dir(folder)
                .unwrap()
                .map(|entry| entry.unwrap().metadata().unwrap().len() as usize)
                .sum::<usize>()
        })
        .max()
        .unwrap();
    let bounded = DiskOpts {
        budget: 3 * longest + 3 * 4096,
        ..disk(&folder.0)
    };
    let mut loaded = Loaded::new(2, Some(bounded.clone()));
    assert!(loaded.ask(&prompts[0]).1 > 0);
    drop(loaded);
    let mut loaded = Loaded::new(2, Some(bounded.clone()));
    let (reply, _) = loaded.ask(&prompts[3]);
    let last = follow_up(&prompts[3], &reply, 3, 0);
    loaded.ask(&last);
    assert_eq!(
        loaded.unload(),
        1,
        "a new one gets its room at its second turn"
    );
    assert_eq!(folder.files().len(), 3);
    let mut loaded = Loaded::new(4, Some(bounded));
    let reused: Vec<bool> = [0, 2, 3, 1]
        .iter()
        .map(|&of: &usize| loaded.ask(if of == 3 { &last } else { &prompts[of] }).1 > 0)
        .collect();
    assert_eq!(reused, [true, true, true, false]);
}

#[test]
fn a_full_disk_costs_the_files_only() {
    let folder = Folder::new("full");
    let prompts = first_prompts(5);
    let full = DiskOpts {
        free_floor: u64::MAX,
        ..disk(&folder.0)
    };
    let mut loaded = Loaded::new(2, Some(full));
    for prompt in &prompts {
        assert_eq!(loaded.ask(prompt).0, cold(prompt));
    }
    assert_eq!(loaded.scheduler.persist_all(&loaded.lm, LIMIT), 0);
    let stats = loaded.stats();
    assert!(stats.refused["disk"] > 0, "{stats:?}");
    assert_eq!((stats.disk_entries, stats.disk_written.0), (0, 0));
    assert!(folder.files().is_empty());
    let next = [prompts[4].clone(), message(9, 100)].concat();
    let (reply, cached) = loaded.ask(&next);
    assert_eq!(reply, cold(&next));
    assert_eq!(
        cached,
        last_chunk(&prompts[4], CHUNK),
        "memory still serves"
    );
}

/// More conversations than the slots and the memory hold: the evicted ones are read back.
#[test]
fn a_conversation_evicted_from_memory_comes_back_from_its_file() {
    let folder = Folder::new("evicted");
    let prompts = first_prompts(8);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let replies: Vec<Vec<u32>> = prompts.iter().map(|prompt| loaded.ask(prompt).0).collect();
    let next = follow_up(&prompts[0], &replies[0], 0, 0);
    let (reply, cached) = loaded.ask(&next);
    assert_eq!(reply, cold(&next));
    assert_eq!(cached, last_chunk(&prompts[0], CHUNK));
    assert_eq!(loaded.stats().disk_hits, 1);
}

/// A turn is on disk while another request still runs: what is there when the process is killed
/// (a copy of the files) serves the next turn.
#[test]
fn a_turn_that_ended_is_written_while_others_run() {
    let folder = Folder::new("busy");
    let killed = Folder::new("killed");
    let prompts = first_prompts(2);
    let mut loaded = Loaded::new(2, Some(disk(&folder.0)));
    let endless = SeqRequest {
        max_tokens: 4000,
        ..request(8, prompts[1].clone())
    };
    loaded.scheduler.submit(endless).unwrap();
    loaded
        .scheduler
        .submit(request(7, prompts[0].clone()))
        .unwrap();
    let mut reports = Vec::new();
    while loaded.stats().disk_written.0 == 0 {
        reports.push(loaded.scheduler.step(&loaded.lm).unwrap());
        assert!(!loaded.scheduler.is_idle(), "nothing was written");
        std::thread::yield_now();
    }
    std::fs::create_dir_all(&killed.0).unwrap();
    for from in folder.files() {
        let to = killed.0.join(from.file_name().unwrap());
        std::fs::create_dir_all(&to).unwrap();
        for file in std::fs::read_dir(&from).unwrap() {
            let file = file.unwrap();
            std::fs::copy(file.path(), to.join(file.file_name())).unwrap();
        }
    }
    let (reply, _) = results(&reports)[&7].clone();
    let next = follow_up(&prompts[0], &reply, 0, 0);
    let mut restarted = Loaded::new(2, Some(disk(&killed.0)));
    let reused = last_chunk(&prompts[0], CHUNK);
    assert_eq!(restarted.ask(&next), (cold(&next), reused));
}
