//! One SnakeDuel game: the rules of `snakeduel/engine.py`, the frozen reference.
//!
//! Board 10x10, cell = 10*y + x, two snakes, five apples, 100 rounds, apple target 50.
//! Moves are simultaneous. A snake's new body is [new head] + old body, minus the old tail unless it ate.
//! Deaths are judged against the new bodies: off the board (wall), own new body after the head (self),
//! the other new head (head_on), the other new body after its head (body). The engine.py loop order is kept,
//! so when two reasons apply the later one in that loop is recorded. Apples respawn uniformly on free cells.

pub const W: i8 = 10;
pub const H: i8 = 10;
pub const CELLS: usize = 100;
pub const NUM_APPLES: usize = 5;
pub const APPLE_TARGET: i16 = 50;
pub const MAX_ROUNDS: i16 = 100;
const RING: usize = 128; // longest possible body is 1 + MAX_ROUNDS = 101

/// UP, DOWN, LEFT, RIGHT, as in engine.py DIRECTIONS.
pub const DIRS: [(i8, i8); 4] = [(0, 1), (0, -1), (-1, 0), (1, 0)];

pub const DEATH_NONE: u8 = 0;
pub const DEATH_WALL: u8 = 1;
pub const DEATH_SELF: u8 = 2;
pub const DEATH_HEAD_ON: u8 = 3;
pub const DEATH_BODY: u8 = 4;

pub const END_RUNNING: u8 = 0;
pub const END_APPLE_TARGET: u8 = 1;
pub const END_BOTH_DEAD: u8 = 2;
pub const END_OPPONENT_DEAD: u8 = 3;
pub const END_MAX_ROUNDS: u8 = 4;

pub const WINNER_NONE: i8 = -1; // game still running
pub const WINNER_DRAW: i8 = 2;

pub type Coord = (i8, i8);

#[inline]
pub fn in_bounds(c: Coord) -> bool {
    c.0 >= 0 && c.0 < W && c.1 >= 0 && c.1 < H
}

#[inline]
pub fn idx(c: Coord) -> usize {
    c.1 as usize * W as usize + c.0 as usize
}

#[inline]
pub fn add(c: Coord, d: (i8, i8)) -> Coord {
    (c.0 + d.0, c.1 + d.1)
}

/// splitmix64: a small, fast, seedable generator. Apple spawns need only uniform choice, not engine.py's stream.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in 0..n by rejection, n > 0.
    pub fn below(&mut self, n: u32) -> u32 {
        let n64 = n as u64;
        let zone = u64::MAX - (u64::MAX % n64);
        loop {
            let x = self.next_u64();
            if x < zone {
                return (x % n64) as u32;
            }
        }
    }
}

#[derive(Clone)]
pub struct Snake {
    ring: [Coord; RING],
    head: usize,
    pub len: usize,
    /// Segments of this body on each cell (off-board segments are not counted).
    pub occ: [u8; CELLS],
    pub alive: bool,
    pub score: i16,
    pub death: u8,
}

impl Snake {
    pub fn new(body: &[Coord]) -> Self {
        let mut s = Snake { ring: [(0, 0); RING], head: 0, len: 0, occ: [0; CELLS], alive: true, score: 0,
                            death: DEATH_NONE };
        for (i, &c) in body.iter().enumerate() {
            s.ring[i] = c;
            if in_bounds(c) {
                s.occ[idx(c)] += 1;
            }
        }
        s.len = body.len();
        s
    }
    /// Segment i, counted from the head (0).
    #[inline]
    pub fn seg(&self, i: usize) -> Coord {
        self.ring[(self.head + i) % RING]
    }
    #[inline]
    pub fn head_c(&self) -> Coord {
        self.seg(0)
    }
    #[inline]
    pub fn tail_c(&self) -> Coord {
        self.seg(self.len - 1)
    }
    pub fn body(&self) -> Vec<Coord> {
        (0..self.len).map(|i| self.seg(i)).collect()
    }
    /// Is in-bounds cell c in this snake's next body after the head, if it moves and eats (or not)?
    /// That is the old body, minus the old tail unless it eats.
    #[inline]
    pub fn in_next_tail_part(&self, c: Coord, ate: bool) -> bool {
        let k = self.occ[idx(c)] as i32 - (!ate && self.tail_c() == c) as i32;
        k > 0
    }
    /// Is in-bounds cell c in body[:-1] (the cells still occupied next turn if this snake does not eat)?
    #[inline]
    pub fn in_all_but_tail(&self, c: Coord) -> bool {
        self.in_next_tail_part(c, false)
    }
    fn push_head(&mut self, c: Coord, ate: bool) {
        if ate {
            self.len += 1;
        } else {
            let t = self.tail_c();
            if in_bounds(t) {
                self.occ[idx(t)] -= 1;
            }
        }
        self.head = (self.head + RING - 1) % RING;
        self.ring[self.head] = c;
        if in_bounds(c) {
            self.occ[idx(c)] += 1;
        }
    }
}

#[derive(Clone)]
pub struct Game {
    pub s: [Snake; 2],
    /// In engine.py list order: an eaten apple is removed in place, a new one is appended.
    pub apples: Vec<Coord>,
    pub apple_at: [bool; CELLS],
    pub round: i16,
    pub over: bool,
    pub winner: i8,
    pub end: u8,
    pub rng: Rng,
    pub bot_rng: Rng,
}

/// Where respawned apples come from: the game's generator, or a fixed list (to replay engine.py's choices).
pub enum Spawns<'a> {
    Random,
    Forced(&'a [Coord], usize),
}

impl Game {
    pub fn new(seed: u64) -> Self {
        let mut g = Game { s: [Snake::new(&[(0, 0)]), Snake::new(&[(0, 1)])], apples: Vec::with_capacity(NUM_APPLES),
                           apple_at: [false; CELLS], round: 0, over: false, winner: WINNER_NONE, end: END_RUNNING,
                           rng: Rng::new(seed), bot_rng: Rng::new(seed ^ 0xA5A5_5A5A_DEAD_BEEF) };
        g.reset();
        g
    }

    /// Two distinct random start cells, then apples on free cells, as engine.py's __post_init__.
    pub fn reset(&mut self) {
        let a = self.rng.below(CELLS as u32);
        let mut b = self.rng.below(CELLS as u32 - 1);
        if b >= a {
            b += 1;
        }
        let cell = |k: u32| ((k % W as u32) as i8, (k / W as u32) as i8);
        self.s = [Snake::new(&[cell(a)]), Snake::new(&[cell(b)])];
        self.apples.clear();
        self.apple_at = [false; CELLS];
        self.round = 0;
        self.over = false;
        self.winner = WINNER_NONE;
        self.end = END_RUNNING;
        while self.apples.len() < NUM_APPLES && self.spawn(&mut Spawns::Random).expect("random spawn") {}
    }

    /// Replace the state, for replaying recorded engine.py games.
    pub fn set_state(&mut self, bodies: [&[Coord]; 2], apples: &[Coord], round: i16, scores: [i16; 2]) {
        self.s = [Snake::new(bodies[0]), Snake::new(bodies[1])];
        self.s[0].score = scores[0];
        self.s[1].score = scores[1];
        self.apples = apples.to_vec();
        self.apple_at = [false; CELLS];
        for &a in apples {
            self.apple_at[idx(a)] = true;
        }
        self.round = round;
        self.over = false;
        self.winner = WINNER_NONE;
        self.end = END_RUNNING;
    }

    #[inline]
    pub fn is_free(&self, c: usize) -> bool {
        !self.apple_at[c] && !(self.s[0].alive && self.s[0].occ[c] > 0) && !(self.s[1].alive && self.s[1].occ[c] > 0)
    }

    pub fn free_count(&self) -> usize {
        (0..CELLS).filter(|&c| self.is_free(c)).count()
    }

    /// Add one apple on a free cell. Ok(false) when no cell is free; Err when a forced cell is not free.
    fn spawn(&mut self, src: &mut Spawns) -> Result<bool, String> {
        let free = self.free_count();
        if free == 0 {
            return Ok(false);
        }
        let c = match src {
            Spawns::Random => {
                let mut k = self.rng.below(free as u32) as usize;
                let mut found = 0;
                for c in 0..CELLS {
                    if self.is_free(c) {
                        if k == 0 {
                            found = c;
                            break;
                        }
                        k -= 1;
                    }
                }
                found
            }
            Spawns::Forced(list, pos) => {
                let Some(&a) = list.get(*pos) else { return Err("forced spawn list exhausted".into()) };
                *pos += 1;
                if !in_bounds(a) || !self.is_free(idx(a)) {
                    return Err(format!("forced apple {a:?} is not on a free cell"));
                }
                idx(a)
            }
        };
        self.apple_at[c] = true;
        self.apples.push(((c % W as usize) as i8, (c / W as usize) as i8));
        Ok(true)
    }

    /// One simultaneous round. `moves` index DIRS; a dead snake's move is ignored. No-op on a finished game.
    pub fn step(&mut self, moves: [u8; 2], src: &mut Spawns) -> Result<(), String> {
        if self.over {
            return Ok(());
        }
        let alive = [self.s[0].alive, self.s[1].alive];
        let mut nh = [(0i8, 0i8); 2];
        let mut ate = [false; 2];
        for i in 0..2 {
            if alive[i] {
                nh[i] = add(self.s[i].head_c(), DIRS[(moves[i] & 3) as usize]);
                ate[i] = in_bounds(nh[i]) && self.apple_at[idx(nh[i])];
            }
        }
        let mut dead = [DEATH_NONE; 2];
        for i in 0..2 {
            if !alive[i] {
                continue;
            }
            let h = nh[i];
            if !in_bounds(h) {
                dead[i] = DEATH_WALL;
                continue;
            }
            for o in 0..2 {
                if !alive[o] {
                    continue;
                }
                if o == i {
                    if self.s[o].in_next_tail_part(h, ate[o]) {
                        dead[i] = DEATH_SELF;
                    }
                } else if h == nh[o] {
                    dead[i] = DEATH_HEAD_ON;
                } else if self.s[o].in_next_tail_part(h, ate[o]) {
                    dead[i] = DEATH_BODY;
                }
            }
        }
        for i in 0..2 {
            if !alive[i] {
                continue;
            }
            self.s[i].push_head(nh[i], ate[i]);
            if dead[i] != DEATH_NONE {
                self.s[i].alive = false;
                self.s[i].death = dead[i];
            } else if ate[i] {
                self.s[i].score += 1;
                let c = idx(nh[i]);
                self.apple_at[c] = false;
                let p = self.apples.iter().position(|&a| a == nh[i]).expect("eaten apple is listed");
                self.apples.remove(p);
            }
        }
        self.round += 1;
        while self.apples.len() < NUM_APPLES && self.spawn(src)? {}
        if let Spawns::Forced(list, pos) = src {
            if *pos != list.len() {
                return Err(format!("{} forced spawns given, {} used", list.len(), pos));
            }
        }
        self.check_end();
        Ok(())
    }

    fn check_end(&mut self) {
        let (a, b) = (&self.s[0], &self.s[1]);
        if a.score >= APPLE_TARGET || b.score >= APPLE_TARGET {
            self.finish_by_score(END_APPLE_TARGET);
        } else if !a.alive && !b.alive {
            self.finish_by_score(END_BOTH_DEAD);
        } else if !a.alive || !b.alive {
            self.over = true;
            self.winner = if a.alive { 0 } else { 1 };
            self.end = END_OPPONENT_DEAD;
        } else if self.round >= MAX_ROUNDS {
            self.finish_by_score(END_MAX_ROUNDS);
        }
    }

    fn finish_by_score(&mut self, reason: u8) {
        self.over = true;
        self.end = reason;
        let (a, b) = (self.s[0].score, self.s[1].score);
        self.winner = if a == b { WINNER_DRAW } else if a > b { 0 } else { 1 };
    }

    /// Cells that are certainly occupied next turn from `seat`'s side: its own body but the tail, and the
    /// whole opponent body while it is alive (its tail stays if it eats). The policy_wrapper / bots.py rule.
    #[inline]
    pub fn blocked(&self, seat: usize, c: Coord) -> bool {
        let me = &self.s[seat];
        let op = &self.s[1 - seat];
        me.in_all_but_tail(c) || (op.alive && op.occ[idx(c)] > 0)
    }

    /// Moves that do not die on the spot by that rule (head-on collisions are not considered).
    pub fn safe(&self, seat: usize) -> [bool; 4] {
        let h = self.s[seat].head_c();
        let mut out = [false; 4];
        for (k, &d) in DIRS.iter().enumerate() {
            let n = add(h, d);
            out[k] = in_bounds(n) && !self.blocked(seat, n);
        }
        out
    }
}

/// Observation channels: 0 own body, 1 opponent body, 2 apples. A body cell holds its turns-to-vacate
/// counted from the tail: tail 1, ..., head = length. Off-board segments are not drawn.
pub const OBS_CHANNELS: usize = 3;
pub const OBS_SCALARS: usize = 3; // round, own score, opponent score

pub fn observe(g: &Game, seat: usize, board: &mut [u8], scalars: &mut [i16], safe: &mut [bool]) {
    board.fill(0);
    for (ch, who) in [(0usize, seat), (1usize, 1 - seat)] {
        let s = &g.s[who];
        for i in 0..s.len {
            let c = s.seg(i);
            if in_bounds(c) {
                board[ch * CELLS + idx(c)] = (s.len - i) as u8;
            }
        }
    }
    for &a in &g.apples {
        board[2 * CELLS + idx(a)] = 1;
    }
    scalars[0] = g.round;
    scalars[1] = g.s[seat].score;
    scalars[2] = g.s[1 - seat].score;
    safe.copy_from_slice(&g.safe(seat));
}
