//! Structured logging layer bridging host `tracing` events and Slot 12 guest logs.
#![forbid(unsafe_code)]

use core::fmt;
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

/// `tracing_subscriber` layer forwarding structured logs to a shared [`LogRingBuffer`].
#[derive(Default, Debug, Clone)]
pub struct KalpaLogLayer {
    buffer: Arc<Mutex<LogRingBuffer>>,
}

impl KalpaLogLayer {
    /// Creates a new [`KalpaLogLayer`] backed by `buffer`.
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

struct EventVisitor {
    message: String,
    fields: String,
}

impl EventVisitor {
    fn new() -> Self {
        Self {
            message: String::new(),
            fields: String::new(),
        }
    }

    fn finish(mut self) -> String {
        if self.fields.is_empty() {
            self.message
        } else if self.message.is_empty() {
            self.fields
        } else {
            self.message.push(' ');
            self.message.push_str(&self.fields);
            self.message
        }
    }
}

impl Visit for EventVisitor {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message.clear();
            self.message.push_str(value);
        } else {
            if !self.fields.is_empty() {
                self.fields.push_str(", ");
            }
            self.fields.push_str(field.name());
            self.fields.push('=');
            self.fields.push_str(value);
        }
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        use core::fmt::Write;
        if field.name() == "message" {
            self.message.clear();
            let _ = write!(self.message, "{value:?}");
        } else {
            if !self.fields.is_empty() {
                self.fields.push_str(", ");
            }
            let _ = write!(self.fields, "{}={value:?}", field.name());
        }
    }
}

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
        let mut visitor = EventVisitor::new();
        event.record(&mut visitor);
        let entry = LogEntry {
            level: map_level(meta.level()),
            target: meta.target().to_owned(),
            message: visitor.finish(),
        };
        self.buffer.lock().push(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tracing_subscriber::prelude::*;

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
