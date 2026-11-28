//! Structured logging layer bridging host `tracing` events and Slot 12 guest logs into
//! [`LogRingBuffer`].
//!
//! # Log Flow
//!
//! ```text
//! Host Rust (`tracing::info!`, `warn!`, ...) ──┐
//!                                              ├─► tracing_subscriber::Registry
//! Guest FFI Slot 12 (`log_event`) ─────────────┘      └─► KalpaLogLayer::on_event
//!                                                           └─► Arc<Mutex<LogRingBuffer>> (cap 512)
//!                                                                 └─► drain_into(&mut world_ring)
//! ```
//!
//! Registering [`KalpaLogLayer`] on the application's `tracing_subscriber` lets a host app inspect
//! both Rust engine logs and `.kratu` / `.cdylib` script diagnostics in one bounded FIFO buffer
//! without coupling `kalpa_runtime` to any UI framework.
#![forbid(unsafe_code)]

use core::fmt::{self, Write};
use std::sync::Arc;

use kalpa_abi::{
    LOG_LEVEL_DEBUG, LOG_LEVEL_ERROR, LOG_LEVEL_INFO, LOG_LEVEL_TRACE, LOG_LEVEL_WARN,
};
use parking_lot::Mutex;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

use crate::types::{LogEntry, LogRingBuffer};

/// `tracing_subscriber::Layer` capturing structured events into a shared [`LogRingBuffer`].
///
/// Cloning [`KalpaLogLayer`] shares the same underlying `Arc<Mutex<LogRingBuffer>>`, so a host app
/// can pass one clone to `tracing_subscriber::registry().with(...)` and keep another to drain into
/// its Bevy [`LogRingBuffer`] resource each frame.
#[derive(Default, Debug, Clone)]
pub struct KalpaLogLayer {
    buffer: Arc<Mutex<LogRingBuffer>>,
}

impl KalpaLogLayer {
    /// Creates a new [`KalpaLogLayer`] backed by an existing shared `buffer`.
    pub fn new(buffer: Arc<Mutex<LogRingBuffer>>) -> Self {
        Self { buffer }
    }

    /// Returns a cloned handle to the underlying shared [`LogRingBuffer`].
    pub fn shared_buffer(&self) -> Arc<Mutex<LogRingBuffer>> {
        Arc::clone(&self.buffer)
    }

    /// Drains all currently buffered entries into `dst`, preserving oldest-first order.
    pub fn drain_into(&self, dst: &mut LogRingBuffer) {
        let mut guard = self.buffer.lock();
        for entry in guard.entries().iter().cloned() {
            dst.push(entry);
        }
        guard.clear();
    }
}

/// `tracing` field visitor formatting the event `message` followed by `key=value` extra fields.
#[derive(Default)]
struct EventVisitor {
    message: String,
    fields: String,
}

impl EventVisitor {
    fn push_field(&mut self, name: &str, value: fmt::Arguments<'_>) {
        if !self.fields.is_empty() {
            self.fields.push_str(", ");
        }
        let _ = write!(self.fields, "{name}={value}");
    }

    fn finish(mut self) -> String {
        match (self.message.is_empty(), self.fields.is_empty()) {
            (_, true) => self.message,
            (true, false) => self.fields,
            (false, false) => {
                self.message.push(' ');
                self.message.push_str(&self.fields);
                self.message
            }
        }
    }
}

impl Visit for EventVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.clear();
            self.message.push_str(value);
        } else {
            self.push_field(field.name(), format_args!("{value}"));
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        if field.name() == "message" {
            self.message.clear();
            let _ = write!(self.message, "{value:?}");
        } else {
            self.push_field(field.name(), format_args!("{value:?}"));
        }
    }
}

/// Converts a `tracing::Level` into the corresponding `kalpa_abi::LOG_LEVEL_*` discriminant.
fn map_level(level: &Level) -> u32 {
    match *level {
        Level::TRACE => LOG_LEVEL_TRACE,
        Level::DEBUG => LOG_LEVEL_DEBUG,
        Level::INFO => LOG_LEVEL_INFO,
        Level::WARN => LOG_LEVEL_WARN,
        Level::ERROR => LOG_LEVEL_ERROR,
    }
}

impl<S: Subscriber> Layer<S> for KalpaLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let meta = event.metadata();
        let mut visitor = EventVisitor::default();
        event.record(&mut visitor);
        self.buffer.lock().push(LogEntry {
            level: map_level(meta.level()),
            target: meta.target().to_owned(),
            message: visitor.finish(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::prelude::*;

    /// Verifies that structured `tracing` events (message + typed fields + target + level) are
    /// captured in FIFO order and drained cleanly out of the shared ring buffer.
    #[test]
    fn captures_structured_tracing_events_and_drains() {
        let layer = KalpaLogLayer::default();
        let subscriber = tracing_subscriber::registry().with(layer.clone());
        tracing::subscriber::with_default(subscriber, || {
            tracing::info!(target: "kalpa::test", count = 42u32, "hello world");
            tracing::warn!(target: "kalpa::test", "careful");
        });

        let mut dst = LogRingBuffer::default();
        layer.drain_into(&mut dst);
        assert_eq!(dst.len(), 2);
        let first = dst.entries().front().expect("first");
        assert_eq!(first.level, LOG_LEVEL_INFO);
        assert_eq!(first.target, "kalpa::test");
        assert_eq!(first.message, "hello world count=42");
        let second = dst.entries().back().expect("second");
        assert_eq!(second.level, LOG_LEVEL_WARN);
        assert_eq!(second.message, "careful");
        assert!(layer.shared_buffer().lock().is_empty());
    }
}
