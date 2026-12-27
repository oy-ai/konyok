// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C2: accept test of M4-P01 (`konyok_exec::cube::replay::Replayer`, a mock `Capture`) and
//! M4-P02 (`capture_unsupported_on_cpu`). Named `cube_replay` because `tests/replay.rs` is the
//! M2a runner's (R01-R03) until X02.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    use konyok_core::{Error, Result};
    use konyok_exec::cube::replay::{Capture, Key, Recorded, Replayer, Stepped};
    use std::cell::RefCell;
    use std::rc::Rc;

    /// What the mock saw, in order.
    #[derive(Debug, Default)]
    struct Log {
        ev: Vec<&'static str>,
        fail_stop: bool,
        fail_replay: bool,
    }

    struct Mock(Rc<RefCell<Log>>);
    struct Rec(Rc<RefCell<Log>>);

    impl Recorded for Rec {
        fn replay(&self) -> Result<()> {
            let mut l = self.0.borrow_mut();
            l.ev.push("replay");
            if l.fail_replay {
                return Err(Error::Backend("replay failed".into()));
            }
            Ok(())
        }
    }

    impl Capture for Mock {
        fn prepare(&mut self) -> Result<()> {
            self.0.borrow_mut().ev.push("prepare");
            Ok(())
        }
        fn start(&mut self) -> Result<()> {
            self.0.borrow_mut().ev.push("start");
            Ok(())
        }
        fn stop(&mut self) -> Result<Box<dyn Recorded>> {
            let mut l = self.0.borrow_mut();
            l.ev.push("stop");
            if l.fail_stop {
                return Err(Error::Backend("window not sealed".into()));
            }
            Ok(Box::new(Rec(self.0.clone())))
        }
    }

    fn setup() -> (Rc<RefCell<Log>>, Mock) {
        let l = Rc::new(RefCell::new(Log::default()));
        (l.clone(), Mock(l))
    }

    fn step(r: &mut Replayer, k: &Key, cap: &mut Mock, log: &Rc<RefCell<Log>>) -> Result<Stepped> {
        let l = log.clone();
        r.step(k, cap, &mut || {
            l.borrow_mut().ev.push("run");
            Ok(())
        })
    }

    #[test]
    fn record_then_replay() {
        let (log, mut cap) = setup();
        let mut r = Replayer::new(2, 1);
        let k: Key = vec![(1, 0), (2, 64)];
        let got: Vec<Stepped> = (0..6).map(|_| step(&mut r, &k, &mut cap, &log).unwrap()).collect();
        use Stepped::*;
        assert_eq!(got, [Eager, Eager, Eager, Recorded, Replayed, Replayed]);
        assert_eq!(
            log.borrow().ev,
            ["run", "run", "prepare", "run", "start", "run", "stop", "replay", "replay", "replay"]
        );
        assert_eq!(r.replays(), 3);
        assert!(!r.is_off());
    }

    #[test]
    fn new_key_records_again() {
        let (log, mut cap) = setup();
        let mut r = Replayer::new(1, 1);
        let (a, b): (Key, Key) = (vec![(1, 0)], vec![(1, 8)]);
        use Stepped::*;
        let mut got = Vec::new();
        for k in [&a, &a, &a, &b, &b, &b, &b] {
            got.push(step(&mut r, k, &mut cap, &log).unwrap());
        }
        assert_eq!(got, [Eager, Eager, Recorded, Eager, Eager, Recorded, Replayed]);
        assert_eq!(log.borrow().ev.iter().filter(|e| **e == "start").count(), 2);
    }

    #[test]
    fn failed_capture_turns_off() {
        let (log, mut cap) = setup();
        log.borrow_mut().fail_stop = true;
        let mut r = Replayer::new(0, 1);
        let k: Key = vec![(3, 0)];
        assert_eq!(step(&mut r, &k, &mut cap, &log).unwrap(), Stepped::Eager);
        assert!(step(&mut r, &k, &mut cap, &log).is_err());
        assert!(r.is_off());
        log.borrow_mut().ev.clear();
        for _ in 0..3 {
            assert_eq!(step(&mut r, &k, &mut cap, &log).unwrap(), Stepped::Eager);
        }
        assert_eq!(log.borrow().ev, ["run", "run", "run"]);
    }

    #[test]
    fn failed_replay_turns_off() {
        let (log, mut cap) = setup();
        let mut r = Replayer::new(0, 1);
        let k: Key = vec![(3, 0)];
        assert_eq!(step(&mut r, &k, &mut cap, &log).unwrap(), Stepped::Eager);
        assert_eq!(step(&mut r, &k, &mut cap, &log).unwrap(), Stepped::Recorded);
        log.borrow_mut().fail_replay = true;
        assert!(step(&mut r, &k, &mut cap, &log).is_err());
        assert!(r.is_off());
    }

    #[test]
    fn release_starts_over() {
        let (log, mut cap) = setup();
        let mut r = Replayer::new(1, 1);
        let k: Key = vec![(5, 0)];
        for _ in 0..4 {
            step(&mut r, &k, &mut cap, &log).unwrap();
        }
        r.release(&mut cap);
        assert_eq!(r.replays(), 0);
        log.borrow_mut().ev.clear();
        assert_eq!(step(&mut r, &k, &mut cap, &log).unwrap(), Stepped::Eager);
        assert_eq!(log.borrow().ev, ["run"]);
    }

    /// The host backend has no command stream to record, and says so. The test opens it by name:
    /// the device under test may be a CubeCL one, which prepares a capture.
    #[test]
    fn capture_unsupported_on_cpu() {
        let device = konyok_backend::open(&"flex".parse().unwrap()).unwrap();
        let mut capture = konyok_exec::cube::CubeCapture { device };
        let error = capture.prepare().unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        assert!(!error.to_string().contains("not implemented yet"), "still the stub: {error}");
    }
}
