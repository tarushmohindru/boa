use std::cell::RefCell;

use crate::{Finalize, Gc, Trace};

thread_local! {
    static SAVED: RefCell<Vec<Gc<u64>>> = const { RefCell::new(Vec::new()) };
}

/// A type with a finalizer that saves two handles to its child.
///
/// One handle is not sufficient. The finalize phase also subtracts the handle of the parent, but the
/// `non_root_count` of the child still includes it. With one saved handle the two counts are equal,
/// so the second mark doesn't see the child as rooted.
#[derive(Trace)]
pub(super) struct SavesChild(pub(super) Gc<u64>);

impl Finalize for SavesChild {
    fn finalize(&self) {
        SAVED.with_borrow_mut(|saved| saved.extend([self.0.clone(), self.0.clone()]));
    }
}

impl SavesChild {
    pub(super) fn take_saved() -> Vec<Gc<u64>> {
        SAVED.take()
    }
}

/// Tests for the skipped second mark. They check which objects survive in all builds, and the number
/// of second marks in builds with `gc-stats`.
mod miri {
    use std::cell::{Cell, RefCell};

    use super::{super::run_test, SavesChild};
    use crate::{
        Ephemeron, Finalize, Gc, GcBox, GcRefCell, Trace, WeakGc, WeakMap, force_collect,
        internals::EphemeronBox, test::Harness,
    };

    const BOX_SIZE: usize = size_of::<GcBox<u64>>();

    #[track_caller]
    fn assert_second_marks(expected: u64) {
        #[cfg(feature = "gc-stats")]
        assert_eq!(crate::stats().remarking_collections, expected);
        #[cfg(not(feature = "gc-stats"))]
        let _ = expected;
    }

    #[test]
    fn dead_parent_and_child_are_freed() {
        run_test(|| {
            drop(Gc::new(Some(Gc::new(1_u64))));

            force_collect();

            Harness::assert_empty_gc();
            assert_second_marks(0);
        });
    }

    #[test]
    fn dead_cycle_is_freed() {
        #[derive(Trace, Finalize)]
        struct Node {
            next: GcRefCell<Option<Gc<Node>>>,
        }

        run_test(|| {
            let first = Gc::new(Node {
                next: GcRefCell::new(None),
            });
            let second = Gc::new(Node {
                next: GcRefCell::new(Some(first.clone())),
            });
            *first.next.borrow_mut() = Some(second.clone());
            drop((first, second));

            force_collect();

            Harness::assert_empty_gc();
            assert_second_marks(0);
        });
    }

    #[test]
    fn child_outlives_dead_parent() {
        run_test(|| {
            let child = Gc::new(1_u64);
            drop(Gc::new(Some(child.clone())));

            force_collect();

            assert_eq!(*child, 1);
            Harness::assert_exact_bytes_allocated(BOX_SIZE);

            // The finalize phase corrected the count of the child, so it can die too.
            drop(child);
            force_collect();

            Harness::assert_empty_gc();
            assert_second_marks(0);
        });
    }

    #[test]
    fn dead_ephemerons_are_cleared() {
        run_test(|| {
            let key = Gc::new(1_u64);
            // This ephemeron stays reachable, but its key and its value die.
            let live = Ephemeron::new(&key, Gc::new(2_u64));
            drop(Ephemeron::new(&key, Gc::new(3_u64)));
            drop(key);

            force_collect();

            assert!(live.value().is_none());
            Harness::assert_exact_bytes_allocated(size_of::<EphemeronBox<u64, Gc<u64>>>());
            assert_second_marks(0);
        });
    }

    #[test]
    fn weak_map_entry_dies_with_its_key() {
        run_test(|| {
            let live_key = Gc::new(1_u64);
            let dead_key = Gc::new(2_u64);
            let mut map = WeakMap::new();
            map.insert(&live_key, Gc::new(10_u64));
            map.insert(&dead_key, Gc::new(20_u64));

            force_collect();
            let bytes = allocated_bytes();
            drop(dead_key);
            // The map drops the handle to the dead entry after the sweep, so the ephemeron of the
            // entry is only freed by the next collection.
            force_collect();
            force_collect();

            // The key, its value and its ephemeron are gone. The other entry is still correct.
            let entry_size = 2 * BOX_SIZE + size_of::<EphemeronBox<u64, Gc<u64>>>();
            Harness::assert_exact_bytes_allocated(bytes - entry_size);
            let entry = map.get(&live_key).expect("the key is live");
            assert_eq!(**entry.value().expect("the key is live"), 10);
            drop(entry);
            assert_second_marks(0);
        });
    }

    #[test]
    fn dead_weak_map_is_freed() {
        run_test(|| {
            let key = Gc::new(1_u64);
            let mut map = WeakMap::new();
            map.insert(&key, Gc::new(10_u64));
            drop(map);

            force_collect();
            force_collect();

            assert_eq!(*key, 1);
            assert!(!crate::has_weak_maps());
            Harness::assert_exact_bytes_allocated(BOX_SIZE);
            assert_second_marks(0);
        });
    }

    #[test]
    fn finalizer_runs_once_and_can_use_a_handle() {
        thread_local!(static CALLS: Cell<u32> = const { Cell::new(0) });

        /// Clones its handle, but doesn't save the clone.
        #[derive(Trace)]
        struct Reads(Gc<u64>);

        impl Finalize for Reads {
            fn finalize(&self) {
                assert_eq!(*self.0.clone(), 1);
                CALLS.set(CALLS.get() + 1);
            }
        }

        run_test(|| {
            drop(Gc::new(Reads(Gc::new(1))));

            force_collect();
            force_collect();

            assert_eq!(CALLS.get(), 1);
            Harness::assert_empty_gc();
            assert_second_marks(0);
        });
    }

    #[test]
    fn saved_child_survives() {
        run_test(|| {
            drop(Gc::new(SavesChild(Gc::new(7))));

            force_collect();

            let saved = SavesChild::take_saved();
            assert_eq!(*saved[0], 7);
            Harness::assert_exact_bytes_allocated(BOX_SIZE);
            assert_second_marks(1);

            drop(saved);
            force_collect();

            Harness::assert_empty_gc();
            assert_second_marks(1);
        });
    }

    #[test]
    fn saved_weak_reference_stays_valid() {
        thread_local! {
            static SAVED: RefCell<Vec<WeakGc<u64>>> = const { RefCell::new(Vec::new()) };
        }

        /// Saves two handles to its weak reference. See [`SavesChild`] for the reason.
        #[derive(Trace)]
        struct SavesWeak(WeakGc<u64>);

        impl Finalize for SavesWeak {
            fn finalize(&self) {
                SAVED.with_borrow_mut(|saved| saved.extend([self.0.clone(), self.0.clone()]));
            }
        }

        run_test(|| {
            let key = Gc::new(1);
            drop(Gc::new(SavesWeak(WeakGc::new(&key))));

            force_collect();

            let saved = SAVED.take();
            // The finalize phase cleared the reference, but its allocation must still be valid.
            assert!(saved[0].upgrade().is_none());
            assert_eq!(*key, 1);
            assert_second_marks(1);
        });
    }

    #[test]
    fn upgraded_weak_reference_keeps_its_target() {
        thread_local! {
            static SAVED: RefCell<Option<Gc<u64>>> = const { RefCell::new(None) };
        }

        /// Upgrades a weak reference and saves the result.
        #[derive(Trace)]
        struct Upgrades(WeakGc<u64>);

        impl Finalize for Upgrades {
            fn finalize(&self) {
                SAVED.set(self.0.upgrade());
            }
        }

        run_test(|| {
            // Both objects are dead when the finalizer upgrades the reference.
            let target = Gc::new(7);
            drop(Gc::new(Upgrades(WeakGc::new(&target))));
            drop(target);

            force_collect();

            let saved = SAVED.take().expect("the reference was live");
            assert_eq!(*saved, 7);
            assert_second_marks(1);
        });
    }

    fn allocated_bytes() -> usize {
        crate::BOA_GC.with(|current| current.borrow().runtime.bytes_allocated)
    }
}
