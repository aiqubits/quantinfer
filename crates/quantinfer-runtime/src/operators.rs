//! Optional caller-thread operator timings. Wall times include work in the CPU
//! pool. No clock reads or dynamic registration in normal execution.
use std::{cell::RefCell, collections::BTreeMap, marker::PhantomData, rc::Rc, time::Instant};

#[derive(Default, Debug, serde::Serialize)]
pub struct Timing {
    pub calls: u64,
    pub elapsed_ns: u128,
}
type Totals = BTreeMap<&'static str, Timing>;
thread_local! {
    static ACTIVE:RefCell<Option<Totals>>=const {RefCell::new(None)};
}

/// One scope per caller. Dropping it also clears partial results after errors.
pub struct OperatorTrace(PhantomData<Rc<()>>);

impl OperatorTrace {
    pub fn start() -> Option<Self> {
        ACTIVE.with_borrow_mut(|slot| {
            if slot.is_some() {
                return None;
            }
            *slot = Some(Totals::new());
            Some(Self(PhantomData))
        })
    }
    pub fn take(&mut self) -> BTreeMap<&'static str, Timing> {
        ACTIVE.with_borrow_mut(|slot| std::mem::take(slot.as_mut().expect("active trace")))
    }
}
impl Drop for OperatorTrace {
    fn drop(&mut self) {
        ACTIVE.set(None);
    }
}

#[inline]
pub(crate) fn timed<T>(name: &'static str, run: impl FnOnce() -> T) -> T {
    timed_if(name, run, |_| true)
}

/// A declined attempt must not show up alongside the individual fallback calls.
#[inline]
pub(crate) fn timed_group<T, E>(
    name: &'static str,
    run: impl FnOnce() -> Result<Option<T>, E>,
) -> Result<Option<T>, E> {
    timed_if(name, run, |result| matches!(result, Ok(Some(_))))
}

#[inline]
fn timed_if<T>(name: &'static str, run: impl FnOnce() -> T, record: impl FnOnce(&T) -> bool) -> T {
    if !ACTIVE.with_borrow(Option::is_some) {
        return run();
    }
    let start = Instant::now();
    let result = run();
    let elapsed = start.elapsed().as_nanos();
    if !record(&result) {
        return result;
    }
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(totals) = slot {
            let t = totals.entry(name).or_default();
            t.calls += 1;
            t.elapsed_ns += elapsed;
        }
    });
    result
}
