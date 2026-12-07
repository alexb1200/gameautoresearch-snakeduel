//! Python bindings. Batched calls take or fill contiguous numpy arrays and run over games with rayon,
//! with the GIL released.

use crate::bots;
use crate::core::{self, Coord, Game, Spawns, CELLS, OBS_CHANNELS, OBS_SCALARS};
use numpy::ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

const DEATH_NAMES: [&str; 5] = ["", "wall", "self", "head_on", "body"];
const END_NAMES: [&str; 5] = ["", "apple_target", "both_dead", "opponent_dead", "max_rounds"];

fn check_shape(name: &str, got: &[usize], want: &[usize]) -> PyResult<()> {
    if got != want {
        return Err(PyValueError::new_err(format!("{name} has shape {got:?}, expected {want:?}")));
    }
    Ok(())
}

fn seed_for(seed: u64, i: usize) -> u64 {
    seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17)
}

/// n independent games. Seat 0 and seat 1 are the two snakes of engine.py (ids 0 and 1).
#[pyclass(module = "snake_engine")]
pub struct SnakeGames {
    games: Vec<Game>,
}

#[pymethods]
impl SnakeGames {
    #[new]
    fn new(n: usize, seed: u64) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("n must be positive"));
        }
        Ok(SnakeGames { games: (0..n).map(|i| Game::new(seed_for(seed, i))).collect() })
    }

    #[getter]
    fn n(&self) -> usize {
        self.games.len()
    }

    fn __len__(&self) -> usize {
        self.games.len()
    }

    /// New random starts for every game.
    fn reset(&mut self, py: Python<'_>) {
        let games = &mut self.games;
        py.allow_threads(|| games.par_iter_mut().for_each(|g| g.reset()));
    }

    /// New random starts for the finished games only; returns how many were reset.
    fn reset_done(&mut self, py: Python<'_>) -> usize {
        let games = &mut self.games;
        py.allow_threads(|| {
            games.par_iter_mut().map(|g| if g.over { g.reset(); 1 } else { 0 }).sum()
        })
    }

    /// One round in every unfinished game. actions: uint8 (n, 2), 0 UP 1 DOWN 2 LEFT 3 RIGHT.
    /// running: optional bool (n,); games where it is False are not stepped.
    #[pyo3(signature = (actions, running=None))]
    fn step(&mut self, py: Python<'_>, actions: PyReadonlyArrayDyn<'_, u8>,
            running: Option<PyReadonlyArrayDyn<'_, bool>>) -> PyResult<()> {
        let n = self.games.len();
        check_shape("actions", actions.shape(), &[n, 2])?;
        let a = actions.as_slice()?;
        let r = match &running {
            Some(r) => {
                check_shape("running", r.shape(), &[n])?;
                Some(r.as_slice()?)
            }
            None => None,
        };
        let games = &mut self.games;
        py.allow_threads(|| {
            games.par_iter_mut().enumerate().for_each(|(i, g)| {
                if r.map_or(true, |r| r[i]) {
                    g.step([a[2 * i], a[2 * i + 1]], &mut Spawns::Random).expect("random spawns cannot fail");
                }
            })
        });
        Ok(())
    }

    /// Fill observations for both seats of every game, in place.
    /// board: uint8 (n, 2, 3, 10, 10); scalars: int16 (n, 2, 3); safe: bool (n, 2, 4).
    fn observe(&self, py: Python<'_>, mut board: PyReadwriteArrayDyn<'_, u8>,
               mut scalars: PyReadwriteArrayDyn<'_, i16>, mut safe: PyReadwriteArrayDyn<'_, bool>) -> PyResult<()> {
        let n = self.games.len();
        check_shape("board", board.shape(), &[n, 2, OBS_CHANNELS, 10, 10])?;
        check_shape("scalars", scalars.shape(), &[n, 2, OBS_SCALARS])?;
        check_shape("safe", safe.shape(), &[n, 2, 4])?;
        let b = board.as_slice_mut()?;
        let s = scalars.as_slice_mut()?;
        let f = safe.as_slice_mut()?;
        let games = &self.games;
        py.allow_threads(|| {
            b.par_chunks_mut(OBS_CHANNELS * CELLS)
                .zip(s.par_chunks_mut(OBS_SCALARS))
                .zip(f.par_chunks_mut(4))
                .enumerate()
                .for_each(|(k, ((b, s), f))| core::observe(&games[k / 2], k % 2, b, s, f));
        });
        Ok(())
    }

    /// Baseline bot moves for one seat of every game into out: uint8 (n,). kind: "random_safe" or "floodfill".
    fn bot_moves(&mut self, py: Python<'_>, kind: &str, seat: usize, mut out: PyReadwriteArrayDyn<'_, u8>)
                 -> PyResult<()> {
        let k = match kind {
            "random_safe" => bots::BOT_RANDOM_SAFE,
            "floodfill" => bots::BOT_FLOODFILL,
            _ => return Err(PyValueError::new_err(format!("unknown bot {kind:?}"))),
        };
        if seat > 1 {
            return Err(PyValueError::new_err("seat is 0 or 1"));
        }
        check_shape("out", out.shape(), &[self.games.len()])?;
        let o = out.as_slice_mut()?;
        let games = &mut self.games;
        py.allow_threads(|| {
            games.par_iter_mut().zip(o.par_iter_mut()).for_each(|(g, o)| {
                *o = if g.over { 0 } else { bots::bot_move(g, seat, k) };
            })
        });
        Ok(())
    }

    /// bool (n,): game finished.
    fn done<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        Array1::from_iter(self.games.iter().map(|g| g.over)).into_pyarray(py)
    }

    /// int8 (n,): -1 running, 0 or 1 the winning seat, 2 draw.
    fn winner<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i8>> {
        Array1::from_iter(self.games.iter().map(|g| g.winner)).into_pyarray(py)
    }

    /// uint8 (n,): 0 running, 1 apple_target, 2 both_dead, 3 opponent_dead, 4 max_rounds.
    fn end_reason<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        Array1::from_iter(self.games.iter().map(|g| g.end)).into_pyarray(py)
    }

    /// int16 (n,): rounds played.
    fn rounds<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i16>> {
        Array1::from_iter(self.games.iter().map(|g| g.round)).into_pyarray(py)
    }

    /// int16 (n, 2): apples eaten.
    fn scores<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i16>> {
        self.per_seat(py, |g, s| g.s[s].score)
    }

    /// int16 (n, 2): body lengths.
    fn lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<i16>> {
        self.per_seat(py, |g, s| g.s[s].len as i16)
    }

    /// bool (n, 2): snake alive.
    fn alive<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<bool>> {
        self.per_seat(py, |g, s| g.s[s].alive)
    }

    /// uint8 (n, 2): 0 alive, 1 wall, 2 self, 3 head_on, 4 body.
    fn death_reason<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<u8>> {
        self.per_seat(py, |g, s| g.s[s].death)
    }

    // ---- single-game access, for tests and replays ----

    /// Game i as engine.py names it: bodies, apples (list order), alive, score, death, round, over, winner, end.
    fn state<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyDict>> {
        let g = self.game(i)?;
        let d = PyDict::new(py);
        let bodies: Vec<Vec<(i8, i8)>> = g.s.iter().map(|s| s.body()).collect();
        d.set_item("bodies", bodies)?;
        d.set_item("apples", g.apples.clone())?;
        d.set_item("alive", [g.s[0].alive, g.s[1].alive])?;
        d.set_item("score", [g.s[0].score, g.s[1].score])?;
        let death: Vec<Option<&str>> =
            g.s.iter().map(|s| if s.death == 0 { None } else { Some(DEATH_NAMES[s.death as usize]) }).collect();
        d.set_item("death", death)?;
        d.set_item("round", g.round)?;
        d.set_item("over", g.over)?;
        d.set_item("winner", match g.winner { -1 | 2 => None, w => Some(w) })?;
        d.set_item("end", if g.end == 0 { None } else { Some(END_NAMES[g.end as usize]) })?;
        d.set_item("free", g.free_count())?;
        Ok(d)
    }

    /// Replace game i's state (bodies head first, apples in engine.py list order).
    fn set_state(&mut self, i: usize, bodies: (Vec<Coord>, Vec<Coord>), apples: Vec<Coord>, round: i16,
                 scores: (i16, i16)) -> PyResult<()> {
        if bodies.0.is_empty() || bodies.1.is_empty() {
            return Err(PyValueError::new_err("bodies must be non-empty"));
        }
        let g = self.game_mut(i)?;
        g.set_state([&bodies.0, &bodies.1], &apples, round, [scores.0, scores.1]);
        Ok(())
    }

    /// Step game i alone. `spawns`: the apples engine.py placed this round, in order; None draws them here.
    #[pyo3(signature = (i, move0, move1, spawns=None))]
    fn step_one(&mut self, i: usize, move0: u8, move1: u8, spawns: Option<Vec<Coord>>) -> PyResult<()> {
        let g = self.game_mut(i)?;
        let r = match &spawns {
            Some(list) => g.step([move0, move1], &mut Spawns::Forced(list, 0)),
            None => g.step([move0, move1], &mut Spawns::Random),
        };
        r.map_err(PyValueError::new_err)
    }

    /// One baseline-bot move for game i's seat.
    fn bot_move(&mut self, i: usize, kind: &str, seat: usize) -> PyResult<u8> {
        let k = match kind {
            "random_safe" => bots::BOT_RANDOM_SAFE,
            "floodfill" => bots::BOT_FLOODFILL,
            _ => return Err(PyValueError::new_err(format!("unknown bot {kind:?}"))),
        };
        let g = self.game_mut(i)?;
        Ok(bots::bot_move(g, seat, k))
    }
}

impl SnakeGames {
    fn game(&self, i: usize) -> PyResult<&Game> {
        self.games.get(i).ok_or_else(|| PyIndexError::new_err(format!("game {i} of {}", self.games.len())))
    }
    fn game_mut(&mut self, i: usize) -> PyResult<&mut Game> {
        let n = self.games.len();
        self.games.get_mut(i).ok_or_else(|| PyIndexError::new_err(format!("game {i} of {n}")))
    }
    fn per_seat<'py, T: numpy::Element + Copy>(&self, py: Python<'py>, f: impl Fn(&Game, usize) -> T)
                                                -> Bound<'py, PyArray2<T>> {
        let v: Vec<T> = self.games.iter().flat_map(|g| [f(g, 0), f(g, 1)]).collect();
        Array2::from_shape_vec((self.games.len(), 2), v).expect("shape").into_pyarray(py)
    }
}

#[pymodule]
fn snake_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SnakeGames>()?;
    m.add("MOVES", ("UP", "DOWN", "LEFT", "RIGHT"))?;
    m.add("OBS_CHANNELS", OBS_CHANNELS)?;
    m.add("OBS_SCALARS", OBS_SCALARS)?;
    m.add("MAX_ROUNDS", core::MAX_ROUNDS)?;
    Ok(())
}
