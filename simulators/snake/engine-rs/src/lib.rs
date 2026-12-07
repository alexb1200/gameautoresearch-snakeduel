//! Batched SnakeDuel engine. `core` holds one game's rules, `bots` the two baseline bots,
//! and the PyO3 bindings (feature "python", on by default) live in `python`.

pub mod bots;
pub mod core;

#[cfg(feature = "python")]
mod python;
