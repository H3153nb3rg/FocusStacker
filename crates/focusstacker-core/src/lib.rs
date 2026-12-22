//! Core library of FocusStacker: configuration, input/output and job planning.
//!
//! The functional model is shinestacker (<https://github.com/lucalista/shinestacker>).

pub mod config;
pub mod error;
pub mod image;
pub mod input;
pub mod metrics;
pub mod output;
pub mod plan;
pub mod raw;
pub mod synth;

pub use error::{Error, Result};
