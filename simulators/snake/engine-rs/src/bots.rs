//! The two baseline bots of `snakeduel/bots.py`, move for move (random_safe draws from its own generator).

use crate::core::{add, idx, in_bounds, Coord, Game, CELLS, DIRS};
use std::collections::VecDeque;

pub const BOT_RANDOM_SAFE: u8 = 0;
pub const BOT_FLOODFILL: u8 = 1;

fn neighbors(c: Coord) -> impl Iterator<Item = (usize, Coord)> {
    DIRS.iter().enumerate().map(move |(k, &d)| (k, add(c, d))).filter(|&(_, n)| in_bounds(n))
}

/// bots._flood: cells reached from start, stopping once at least `cap` are seen.
fn flood(start: Coord, blocked: &[bool; CELLS], cap: usize) -> usize {
    let mut seen = [false; CELLS];
    seen[idx(start)] = true;
    let mut count = 1;
    let mut q = VecDeque::with_capacity(CELLS);
    q.push_back(start);
    while count < cap {
        let Some(c) = q.pop_front() else { break };
        for (_, n) in neighbors(c) {
            let i = idx(n);
            if !seen[i] && !blocked[i] {
                seen[i] = true;
                count += 1;
                q.push_back(n);
            }
        }
    }
    count
}

/// bots._bfs_dist: steps from start to the nearest apple, 10**6 when none is reachable.
fn bfs_dist(start: Coord, apples: &[bool; CELLS], blocked: &[bool; CELLS]) -> i64 {
    if apples[idx(start)] {
        return 0;
    }
    let mut seen = [false; CELLS];
    seen[idx(start)] = true;
    let mut q = VecDeque::with_capacity(CELLS);
    q.push_back((start, 0i64));
    while let Some((c, d)) = q.pop_front() {
        for (_, n) in neighbors(c) {
            let i = idx(n);
            if seen[i] || blocked[i] {
                continue;
            }
            if apples[i] {
                return d + 1;
            }
            seen[i] = true;
            q.push_back((n, d + 1));
        }
    }
    1_000_000
}

fn blocked_grid(g: &Game, seat: usize) -> [bool; CELLS] {
    let mut b = [false; CELLS];
    for c in 0..CELLS {
        b[c] = g.blocked(seat, ((c % 10) as i8, (c / 10) as i8));
    }
    b
}

pub fn random_safe(g: &mut Game, seat: usize) -> u8 {
    let safe = g.safe(seat);
    let n = safe.iter().filter(|&&s| s).count();
    if n == 0 {
        return 0;
    }
    let mut k = g.bot_rng.below(n as u32);
    for (m, &s) in safe.iter().enumerate() {
        if s {
            if k == 0 {
                return m as u8;
            }
            k -= 1;
        }
    }
    unreachable!()
}

pub fn floodfill(g: &Game, seat: usize) -> u8 {
    let me = &g.s[seat];
    let op = &g.s[1 - seat];
    let head = me.head_c();
    let blocked = blocked_grid(g, seat);
    let mut op_next = [false; CELLS];
    if op.alive {
        for (_, n) in neighbors(op.head_c()) {
            op_next[idx(n)] = true;
        }
    }
    let mut best: Option<(f64, u8)> = None;
    for (k, n) in neighbors(head) {
        if blocked[idx(n)] {
            continue;
        }
        let mut nb = blocked;
        if in_bounds(head) {
            nb[idx(head)] = true;
        }
        let area = flood(n, &nb, me.len + 2);
        let mut score = 0.0f64;
        if area < me.len + 1 {
            score -= 1000.0 - area as f64;
        }
        if op_next[idx(n)] && op.len >= me.len {
            score -= 500.0;
        }
        score -= bfs_dist(n, &g.apple_at, &nb) as f64;
        if best.map_or(true, |(b, _)| score > b) {
            best = Some((score, k as u8));
        }
    }
    best.map_or(0, |(_, m)| m)
}

pub fn bot_move(g: &mut Game, seat: usize, kind: u8) -> u8 {
    match kind {
        BOT_RANDOM_SAFE => random_safe(g, seat),
        _ => floodfill(g, seat),
    }
}
