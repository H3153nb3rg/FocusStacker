//! Core library of FocusStacker: configuration, input/output, job planning and the stacking itself.
//!
//! The functional model is shinestacker (<https://github.com/lucalista/shinestacker>).

pub mod align;
pub mod balance;
pub mod config;
pub mod denoise;
pub mod depth_map;
pub mod engine;
pub mod error;
pub mod filter;
pub mod gpu;
pub mod image;
pub mod input;
pub mod layers;
pub mod metadata;
pub mod metrics;
pub mod output;
pub mod pipeline;
pub mod plan;
pub mod pyramid;
pub mod raw;
pub mod shot;
pub mod split;
pub mod synth;
pub mod timing;
pub mod transform;

pub use error::{Error, Result};
