use alloc::{collections::VecDeque, sync::Arc};
use wgpu_sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;
use wgpu_sync::{Condvar, CondvarMutex};

use crate::{DeviceError, FenceValue};

#[derive(Debug, Default)]
pub(super) struct Completion {
    state: CondvarMutex<FenceState>,
    changed: Condvar,
}

#[derive(Debug, Default)]
struct FenceState {
    completed: FenceValue,
    failed: bool,
    present_failed: Option<Arc<AtomicBool>>,
    first: usize,
    in_flight: VecDeque<Batch>,
}

#[derive(Debug)]
struct Batch {
    value: FenceValue,
    remaining: usize,
    present: bool,
}

impl FenceState {
    fn lost(&self) -> bool {
        self.failed
            || self
                .present_failed
                .as_ref()
                .is_some_and(|lost| lost.load(Ordering::Acquire))
    }
}

impl Completion {
    pub(super) fn bind(&self, present_failed: &Arc<AtomicBool>) {
        self.state.lock().present_failed = Some(Arc::clone(present_failed));
    }

    pub(super) fn begin_present(&self) -> usize {
        let mut state = self.state.lock();
        let value = state
            .in_flight
            .back()
            .map_or(state.completed, |b| b.value)
            .max(state.completed);
        let ticket = state.first.wrapping_add(state.in_flight.len());
        state.in_flight.push_back(Batch {
            value,
            remaining: 1,
            present: true,
        });
        ticket
    }

    // Tickets identify batches independently of fence values. Metal can deliver
    // callbacks out of order, even within a single submit.
    pub(super) fn begin(&self, value: FenceValue, remaining: usize) -> usize {
        let mut state = self.state.lock();
        let ticket = state.first.wrapping_add(state.in_flight.len());
        state.in_flight.push_back(Batch {
            value,
            remaining,
            present: false,
        });
        ticket
    }

    pub(super) fn finish(&self, ticket: usize, success: bool) {
        let mut state = self.state.lock();
        let index = ticket.wrapping_sub(state.first);
        state.in_flight[index].remaining -= 1;
        state.failed |= !success;
        if !success && state.in_flight[index].present {
            if let Some(lost) = &state.present_failed {
                lost.store(true, Ordering::Release);
            }
        }
        if success && (index != 0 || state.in_flight[0].remaining != 0) {
            return;
        }
        while let Some(&Batch {
            value,
            remaining: 0,
            ..
        }) = state.in_flight.front()
        {
            state.in_flight.pop_front();
            state.completed = state.completed.max(value);
            state.first = state.first.wrapping_add(1);
        }
        self.changed.notify_all();
    }

    pub(super) fn latest(&self) -> Result<FenceValue, DeviceError> {
        let state = self.state.lock();
        if state.lost() {
            return Err(DeviceError::Lost);
        }
        Ok(state.completed)
    }

    // A present may follow an already completed submission with the same value.
    pub(super) fn wait(
        &self,
        target: Option<FenceValue>,
        timeout: Option<Duration>,
    ) -> Result<bool, DeviceError> {
        let mut state = self.state.lock();
        let last = state
            .in_flight
            .iter()
            .rposition(|b| target.is_none_or(|value| b.present && b.value <= value))
            .map(|i| state.first.wrapping_add(i));
        let pending = |state: &mut FenceState| {
            !state.lost()
                && (target.is_some_and(|value| state.completed < value)
                    || last.is_some_and(|ticket| {
                        ticket.wrapping_sub(state.first) < state.in_flight.len()
                    }))
        };
        if let Some(value) = target {
            if state.completed < value && !state.in_flight.iter().any(|b| b.value >= value) {
                return Err(DeviceError::Lost);
            }
        }
        if let Some(timeout) = timeout {
            self.changed.wait_while_for(&mut state, pending, timeout);
        } else {
            self.changed.wait_while(&mut state, pending);
        }
        if state.lost() {
            return Err(DeviceError::Lost);
        }
        Ok(!pending(&mut state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_order_callbacks_wait_for_the_whole_prefix() {
        let fence = Completion::default();
        let first = fence.begin(2, 2);
        let second = fence.begin(5, 1);
        fence.finish(second, true);
        fence.finish(first, true);
        assert_eq!(fence.latest(), Ok(0));
        assert_eq!(fence.wait(Some(2), Some(Duration::ZERO)), Ok(false));
        fence.finish(first, true);
        assert_eq!(fence.wait(Some(5), Some(Duration::ZERO)), Ok(true));
        let third = fence.begin(4, 1);
        fence.finish(third, true);
        assert_eq!(fence.latest(), Ok(5));
    }

    #[test]
    fn earlier_error_cannot_be_hidden_by_later_success() {
        let fence = Completion::default();
        let first = fence.begin(1, 2);
        let second = fence.begin(2, 1);
        fence.finish(first, false);
        assert_eq!(fence.wait(Some(2), None), Err(DeviceError::Lost));
        fence.finish(second, true);
        fence.finish(first, true);
        assert_eq!(fence.latest(), Err(DeviceError::Lost));
        assert_eq!(
            fence.wait(Some(1), Some(Duration::ZERO)),
            Err(DeviceError::Lost)
        );
    }

    #[test]
    fn present_after_submission_completion_blocks_wait_and_propagates_loss() {
        let fence = Completion::default();
        let failed = Arc::default();
        fence.bind(&failed);
        let submit = fence.begin(3, 1);
        fence.finish(submit, true);
        let present = fence.begin_present();
        assert_eq!(fence.wait(Some(3), Some(Duration::ZERO)), Ok(false));
        fence.finish(present, true);
        assert_eq!(fence.wait(Some(3), Some(Duration::ZERO)), Ok(true));
        let next = fence.begin_present();
        fence.finish(next, false);
        assert_eq!(fence.wait(Some(3), None), Err(DeviceError::Lost));
        assert_eq!(fence.latest(), Err(DeviceError::Lost));
        let other = Completion::default();
        other.bind(&failed);
        assert_eq!(other.latest(), Err(DeviceError::Lost));
    }

    #[test]
    fn presentation_drain_distinguishes_timeout_completion_and_loss() {
        let presents = Completion::default();
        let first = presents.begin(0, 1);
        let second = presents.begin(0, 1);
        presents.finish(second, true);
        assert_eq!(
            presents.wait(None, Some(Duration::from_millis(1))),
            Ok(false)
        );
        presents.finish(first, true);
        assert_eq!(presents.wait(None, Some(Duration::ZERO)), Ok(true));
        let third = presents.begin(0, 1);
        presents.finish(third, false);
        assert_eq!(presents.wait(None, None), Err(DeviceError::Lost));
    }
}
