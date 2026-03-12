import heapq
from collections import deque
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np


class Player(NamedTuple):
    x: int
    y: int
    vel_x: int
    vel_y: int

    @property
    def pos(self):
        return np.array([self.x, self.y])

    @property
    def vel(self):
        return np.array([self.vel_x, self.vel_y])


class Circuit(NamedTuple):
    track_shape: Tuple[int, int]
    num_players: int
    visibility_radius: int


# Represents the snapshot of the current turn
class State(NamedTuple):
    circuit: Circuit
    visible_track: (
        np.ndarray
    )  # last visible (2R+1)x(2R+1) window mapped into global coords (3 = not visible)
    players: List[Player]  # list of all players
    agent: Player  # our own bots state


# ==============================================================================
# Persistent world model + lightweight behavior memory
#   We build and maintain a global map from local windows (fog-of-war).
#   Cells may be FREE/WALL/GOAL/START or UNKNOWN (our own sentinel).
# ==============================================================================

UNKNOWN = 2  # internal "we don't know yet" marker


# internal constant to mark cells we havent seen yet
# 0 is free, -1 is wall, 1 is start, 100 is goal, etc. 3 is used for not visible.
# we use 2 as a n internal unknown marker, because fog is not the same as unknown
class Memory:
    def __init__(self, H: int, W: int):
        # Global knowledge grid. Start fully unknown; we overwrite with certain observations.
        # Overwritten as we explore
        self.known = np.full((H, W), UNKNOWN, dtype=int)

        # Short position history to detect oscillations ("ping-pong").
        self.history = deque(maxlen=10)
        self.stuck_counter = 0

        # Deterministic tie-breaker for steering when stuck (alternates R/L).
        self.turn_bias = 1

        # Temporary ban on immediately going back the way we came (after collision/penalty).
        # So if we crash, we cant move that way again for a few turns
        self.forbidden_dir = np.array([0, 0])
        self.forbidden_timer = 0

        # Previous state snapshot used for collision-reset detection.
        # If the judge reset us
        self.last_pos = None
        self.last_vel = None

        # Step index is used to gradually increase caution for UNKNOWN cells.
        # How many turns have passed to adjust risk over time.
        self.step_index = 0

    def integrate_observation(self, ax: int, ay: int, window: np.ndarray, R: int):
        """
        Merge the current (2R+1)x(2R+1) local window into the global 'known' map.

        Intention:
          - Observations with value 3 ("not visible") do NOT overwrite our knowledge.
          - Everything else (-1, 0, 1, 100) is ground truth and should update the map.
        Reasoning:
          - The judge's '3' means "no information this turn", not "wall". We preserve
            older knowledge so the bot can plan with accumulated information over time.
        """
        H, W = self.known.shape

        # Iterate thru all rows of the local window
        for i in range(2 * R + 1):
            # Global row index corresponding to this local window row
            gr = ax - R + i

            # If this row is outside boundaries, skip it.
            if not (0 <= gr < H):
                continue

            # Global column start and end
            cs = ay - R
            ce = ay + R + 1

            # Clip the local row if the window crosses world borders.
            row = window[i]
            cut_left = max(0, -cs)
            cut_right = max(0, ce - W)

            # Slice the local row data to fit inside the map width
            row_clip = row[cut_left : (2 * R + 1) - cut_right]

            ys = max(cs, 0)
            ye = min(ce, W)

            # Only apply new information where we actually saw cells (not '3').
            # Use np.where to selectively update.
            # If the Judge says 3, we keep our old knowledge.
            # Otherwise, we overwrite with the new data.
            self.known[gr, ys:ye] = np.where(
                row_clip == 3, self.known[gr, ys:ye], row_clip
            )

    def update_stuck(self, pos) -> bool:
        """
        Track repeated visits to the same few cells. If we keep cycling, the counter rises.
        After a small threshold the controller can bias a perpendicular turn to break loops.
        """
        p = (int(pos[0]), int(pos[1]))

        if p in self.history:
            self.stuck_counter += 1
        else:
            # gradually forget being stuck
            self.stuck_counter = max(0, self.stuck_counter - 1)

        self.history.append(p)

        # If it exceeds 4, we are stuck.
        return self.stuck_counter >= 4

    def set_forbidden(self, vel):
        """
        For a handful of steps, avoid accelerating back into the direction we just came from.
        This mitigates “bounce back into the same wall after reset”.
        """
        self.forbidden_dir = np.sign(vel)  # Store direction as -1, 0 or 1
        self.forbidden_timer = 5  # Ban lasts for 5 turns

    def tick_forbidden(self):
        """Decay the temporary backtracking ban."""
        if self.forbidden_timer > 0:
            self.forbidden_timer -= 1
            if self.forbidden_timer == 0:
                self.forbidden_dir = np.array([0, 0])

    def note_state(self, pos, vel):
        """Remember current state; used next turn to detect hard collisions/resets."""
        self.last_pos = np.copy(pos)
        self.last_vel = np.copy(vel)

    def detect_collision_reset(self, pos, vel) -> bool:
        """
        Detect if the judge reset us after a collision:
          - last_vel was non-zero,
          - current vel is zero,
          - current pos is close to (last_pos + last_vel).
        This is a robust “we were just penalized” signal without needing extra I/O.
        """
        # Compare against history
        if self.last_pos is None or self.last_vel is None:
            return False

        # If we were moving, but are stopped now
        if np.linalg.norm(self.last_vel) > 0 and np.linalg.norm(vel) == 0:
            # Expected next position calculated with physics
            expected = self.last_pos + self.last_vel
            # If it does not match
            if np.linalg.norm(pos - expected) < 2.0:
                # We are stopped and it's likely a collision reset
                return True

        return False


# ==============================================================================
# Tier-2 I/O
#   Parse the header once, then each per-turn observation. We also produce a
#   “visual” global window (optional) to keep tooling happy.
# ==============================================================================


def read_initial_observation() -> Circuit:
    H, W, N, R = map(int, input().split())
    return Circuit((H, W), N, R)


def read_observation(old_state: State, mem: Memory) -> Optional[State]:
    line = input().strip()
    if line == "~~~END~~~":
        return None

    ax, ay, vx, vy = map(int, line.split())
    agent = Player(ax, ay, vx, vy)

    players = []
    for _ in range(old_state.circuit.num_players):
        px, py = map(int, input().split())
        players.append(Player(px, py, 0, 0))

    R = old_state.circuit.visibility_radius
    H, W = old_state.circuit.track_shape

    # Read the raw (2R+1)x(2R+1) window as provided by the judge.
    window = np.zeros((2 * R + 1, 2 * R + 1), dtype=int)
    for i in range(2 * R + 1):
        window[i] = [int(v) for v in input().split()]

    # Update persistent knowledge with current observations.
    mem.integrate_observation(ax, ay, window, R)

    # For visualization/debugging: project the local window into the global canvas.
    # This preserves '3' outside the visible patch to clearly show fog in tools.
    visible_global = np.full((H, W), 3, dtype=int)
    for i in range(2 * R + 1):
        gr = ax - R + i
        if not (0 <= gr < H):
            continue

        cs = ay - R
        ce = ay + R + 1

        cut_left = max(0, -cs)
        cut_right = max(0, ce - W)
        row_clip = window[i][cut_left : (2 * R + 1) - cut_right]

        ys = max(cs, 0)
        ye = min(ce, W)

        visible_global[gr, ys:ye] = row_clip

    return old_state._replace(
        visible_track=visible_global, players=players, agent=agent
    )


# ==============================================================================
# Geometry / kinematics helpers and safety checks
#   We validate candidate accelerations against walls and basic constraints.
# ==============================================================================


# Raycast
def valid_line(track_like: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> bool:
    """
    Check that the straight segment p1 -> p2 does not “thread” through walls.

    Reasoning:
      With velocity integration (x' = x + v', v' = v + a), diagonal moves can clip
      corner cells. This supersample along the segment and fails if both floor/ceil
      cells are walls at any sample point.
    """
    # Longest axis for sampling
    diff = p2 - p1
    steps = int(max(abs(diff[0]), abs(diff[1])))

    # Case: No movement
    if steps == 0:
        r, c = int(p2[0]), int(p2[1])
        if not (0 <= r < track_like.shape[0] and 0 <= c < track_like.shape[1]):
            return False
        return track_like[r, c] != -1

    # Walk along the line
    for i in range(steps + 1):
        t = i / max(1, steps)  # Interpolation factor 0.0 to 1.0

        x = p1[0] + diff[0] * t
        y = p1[1] + diff[1] * t

        # Check integer cells around the float point (floor and ceil)
        # If the line glazes a wall, it fails
        x0, x1 = int(np.floor(x)), int(np.ceil(x))
        y0, y1 = int(np.floor(y)), int(np.ceil(y))

        def wall(rr, cc):
            # Out of bounds counts as a wall
            if (
                rr < 0
                or cc < 0
                or rr >= track_like.shape[0]
                or cc >= track_like.shape[1]
            ):
                return True
            return track_like[rr, cc] == -1

        # If both sampled corners are walls, we are blocked
        if wall(x0, y0) and wall(x1, y1):
            return False

    return True


def sanitize_no_reverse(vel: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """
    Apply acceleration but clamp components so we never flip sign relative to
    current velocity. This enforces "no immediate reverse" and avoids jitter.
    """
    a = acc.copy()
    new_v = vel + a

    for k in (0, 1):
        if vel[k] != 0 and np.sign(new_v[k]) != np.sign(vel[k]):
            a[k] = -vel[k]

    return np.clip(a, -1, 1)


def right_turn(u: np.ndarray) -> np.ndarray:
    """Rotate direction vector 90° clockwise."""
    return np.array([u[1], -u[0]])


def left_turn(u: np.ndarray) -> np.ndarray:
    """Rotate direction vector 90° counter-clockwise."""
    return np.array([-u[1], u[0]])


# ==============================================================================
# Goal / frontier selection
#   If we know where the goal is, we plan there. Otherwise, head for frontiers:
#   FREE cells that touch UNKNOWN — these expand our knowledge efficiently.
# ==============================================================================


def neighbors4(H, W, r, c):
    """Generator for Up, Down, Left, Right coordinates."""
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < H and 0 <= nc < W:
            yield nr, nc


def collect_goals(known: np.ndarray) -> List[Tuple[int, int]]:
    return [tuple(p) for p in np.argwhere(known == 100)]


# Frontier detection:
#   When the goal is not yet visible, the agent navigates toward "frontier" cells.
#   A frontier is a known free cell that touches at least one unknown cell.
#   This is an exploration heuristic.
#   It helps uncover the map efficiently under fog of war.
def collect_frontiers(known: np.ndarray) -> List[Tuple[int, int]]:
    """
    Return FREE/START/GOAL cells that are adjacent to UNKNOWN.
    Reasoning: going to these cells maximizes information gain and helps reveal the goal.
    """
    H, W = known.shape
    res = []

    for r in range(H):
        for c in range(W):
            if int(known[r, c]) in (0, 1, 100):
                for nr, nc in neighbors4(H, W, r, c):
                    if known[nr, nc] == UNKNOWN:
                        res.append((r, c))
                        break

    return res


# ==============================================================================
# Dijkstra cost field on the knowledge grid
#   FREE = 1, UNKNOWN = 1 + rho (risk premium), WALL = inf
#   We propagate from targets to get a distance-to-target map under our knowledge.
# ==============================================================================


def dijkstra_cost_map(
    known: np.ndarray, targets: List[Tuple[int, int]], rho: float
) -> np.ndarray:
    H, W = known.shape

    INF = 1e12
    dist = np.full((H, W), INF, dtype=float)

    pq = []
    for r, c in targets:
        dist[r, c] = 0.0
        heapq.heappush(pq, (0.0, r, c))

    def cost_of(cellv: int) -> float:
        if cellv == -1:
            return INF  # walls are impassable
        if cellv == UNKNOWN:
            return 1.0 + rho  # unknown is allowed but discouraged
        if cellv == 4:  # oil
            return 1.5  # slightly risky
        if cellv == 5:  # sand
            return 2.0  # slower zone
        return 1.0  # FREE/START/GOAL

    while pq:
        d, r, c = heapq.heappop(pq)
        if d != dist[r, c]:
            continue

        for nr, nc in neighbors4(H, W, r, c):
            nd = d + cost_of(int(known[nr, nc]))
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))

    return dist


# Repeated Bounded Kinodynamic A* in (x, v) space
#   Each turn we run a time-limited A* search in the kinodynamic state space.
#   We stop after a fixed expansion budget or when we reach a promising state.
#   Only the first acceleration along the best partial path is executed.

# Heuristic function:
#   Uses the Dijkstra distance field + a small velocity penalty.
#   This heuristic is static for the duration of the turn and is NOT learned or updated across turns.


def bounded_astar_first_accel(
    start_pos: np.ndarray,
    start_vel: np.ndarray,
    known: np.ndarray,
    distmap: np.ndarray,
    occupied: set[Tuple[int, int]],
    expansion_limit: int,
    w_speed: float,
    rho: float,
) -> Optional[Tuple[int, int]]:
    H, W = known.shape
    ACCELS = [np.array([dr, dc]) for dr in (-1, 0, 1) for dc in (-1, 0, 1)]

    def traversable_cell(r, c) -> bool:
        if not (0 <= r < H and 0 <= c < W):
            return False
        v = int(known[r, c])
        if v == -1:
            return False
        # UNKNOWN is allowed (we price it separately in the distmap).
        return True

    def segment_ok(p1, p2) -> bool:
        # Check only against walls; UNKNOWN is allowed risk.
        # Create a lightweight mask so valid_line() can treat walls uniformly.
        pseudo = np.where(known == -1, -1, 0)
        return valid_line(pseudo, p1, p2)

    def h(pos: np.ndarray, vel: np.ndarray) -> float:
        r, c = int(pos[0]), int(pos[1])
        if not (0 <= r < H and 0 <= c < W):
            return 1e9

        d = distmap[r, c]
        if d >= 1e11:
            return 1e9

        # Small speed term encourages slowing into tight spaces.
        return d + w_speed * float(np.linalg.norm(vel))

    start = (int(start_pos[0]), int(start_pos[1]), int(start_vel[0]), int(start_vel[1]))

    g: Dict[Tuple[int, int, int, int], float] = {start: 0.0}
    parent: Dict[
        Tuple[int, int, int, int], Tuple[Tuple[int, int, int, int], Tuple[int, int]]
    ] = {}

    openh = []
    counter = 0

    heapq.heappush(openh, (h(start_pos, start_vel), counter, start))
    counter += 1

    openset = {start}
    closed = set()

    iters = 0
    best_node = start
    best_f = h(start_pos, start_vel)

    while openh and iters < expansion_limit:
        iters += 1

        f, _, s = heapq.heappop(openh)
        if s in closed:
            continue

        openset.discard(s)
        closed.add(s)

        x, y, vx, vy = s
        pos = np.array([x, y])
        vel = np.array([vx, vy])

        # Early exit if we hit (or are adjacent to) a target cell.
        if distmap[x, y] < 1.0:
            best_node = s
            best_f = f
            break

        if f < best_f:
            best_f = f
            best_node = s

        for a in ACCELS:
            nv = vel + a
            np_ = pos + nv

            r, c = int(np_[0]), int(np_[1])

            if not traversable_cell(r, c):
                continue
            if (r, c) in occupied:
                continue
            if not segment_ok(pos, np_):
                continue

            child = (r, c, int(nv[0]), int(nv[1]))
            if child in closed:
                continue

            tentative_g = g[s] + 1.0
            if child not in g or tentative_g < g[child]:
                g[child] = tentative_g
                parent[child] = (s, (int(a[0]), int(a[1])))

                if child not in openset:
                    heapq.heappush(openh, (tentative_g + h(np_, nv), counter, child))
                    openset.add(child)
                    counter += 1

    # Reconstruct the best partial path and return the first acceleration.
    cur = best_node
    if cur == start and cur not in parent:
        return None

    path: List[Tuple[int, int]] = []
    while cur in parent:
        prev, acc = parent[cur]
        path.append(acc)
        cur = prev

    path.reverse()
    return path[0] if path else None


# ==============================================================================
# Visibility-aware speed cap + safety filter + recovery + final decision
#   The order is “don’t crash”, then “don’t over-speed into fog”, then “plan”.
# ==============================================================================


def runway_ahead(
    known: np.ndarray, pos: np.ndarray, dir_vec: np.ndarray, max_look: int = 7
) -> int:
    """
    Count how many guaranteed FREE cells we can see straight ahead.

    We stop counting at:
      - a WALL,
      - an UNKNOWN cell (fog edge),
      - or the map boundary.

    This value is used to cap speed so we can brake within visible space.
    """
    H, W = known.shape
    run = 0

    for i in range(1, max_look + 1):
        r = int(pos[0] + dir_vec[0] * i)
        c = int(pos[1] + dir_vec[1] * i)

        if not (0 <= r < H and 0 <= c < W):
            break

        v = int(known[r, c])
        if v == -1:
            break
        if v == UNKNOWN:
            break

        run += 1

    return run


def speed_cap_from_runway(runway: int) -> int:
    """
    Simple braking distance estimate in discrete steps:
      v_max ≈ floor(sqrt(2 * runway))
    Intuition: with unit acceleration/deceleration, this is a fair bound to
    avoid overshooting into unseen obstacles.
    """
    import math

    return max(1, int(math.floor((2 * runway) ** 0.5)))


def choose_action(state: State, mem: Memory) -> Tuple[int, int]:
    """
    High-level controller:
      1) Handle collision resets (turn sideways, forbid immediate backtracking).
      2) Enforce visibility-aware speed cap.
      3) If stuck, steer perpendicular once to break loops.
      4) Run a bounded A* search toward GOAL or frontier (whichever exists).
      5) Fallback: coast → gentle accel → steer → brake.
    """
    pos = state.agent.pos
    vel = state.agent.vel
    known = mem.known

    current_cell = int(known[int(pos[0]), int(pos[1])])

    # If we are standing on oil or sand, our acceleration will be ignored.
    # To avoid risky collisions, coast (0,0) or apply a gentle brake.
    if current_cell in (4, 5):
        if np.linalg.norm(vel) > 1:
            brake = np.array([-np.sign(vel[0]), -np.sign(vel[1])], int)
            return (int(brake[0]), int(brake[1]))
        else:
            return (0, 0)

    H, W = state.circuit.track_shape

    # Detect collision penalty → steer away and set a temporary forbidden direction.
    collision = mem.detect_collision_reset(pos, vel)
    mem.tick_forbidden()

    if collision and mem.last_vel is not None and np.linalg.norm(mem.last_vel) > 0:
        mem.set_forbidden(mem.last_vel)

        dir_old = np.sign(mem.last_vel)
        turn = right_turn(dir_old) if mem.turn_bias == 1 else left_turn(dir_old)
        mem.turn_bias *= -1

        if np.any(turn != 0):
            mem.note_state(pos, vel)
            return (int(turn[0]), int(turn[1]))

    # Visibility-aware speed governance.
    dir_vec = np.sign(vel) if np.any(vel != 0) else np.array([1, 0])

    run = runway_ahead(
        known, pos, dir_vec, max_look=max(5, state.circuit.visibility_radius)
    )
    vcap = speed_cap_from_runway(run)
    vcap = min(vcap, 3)  # hard cap for stability
    speed = float(np.linalg.norm(vel))

    # If we keep visiting the same cells, bias a perpendicular steer to break the loop.
    stuck = mem.update_stuck(pos)
    if stuck and np.any(dir_vec != 0):
        steer = right_turn(dir_vec) if mem.turn_bias == 1 else left_turn(dir_vec)
        mem.turn_bias *= -1

        if try_safe(known, pos, vel, steer, mem, state.players):
            mem.note_state(pos, vel)
            return (int(steer[0]), int(steer[1]))

    # Begin braking early if current speed exceeds what we can handle in visible space.
    if speed > vcap + 0.25:
        brake = np.array([-np.sign(vel[0]), -np.sign(vel[1])], dtype=int)

        if try_safe(known, pos, vel, brake, mem, state.players):
            mem.note_state(pos, vel)
            return (int(brake[0]), int(brake[1]))

    # --- Plan toward GOAL or frontiers using a bounded kinodynamic A* search ---
    # This produces a single recommended acceleration for this turn.
    goals = collect_goals(known)
    rho = min(1.5, 0.3 + 0.003 * mem.step_index)  # become more conservative over time
    # If the goal is not visible, switch to exploration mode:
    # frontier targets guide the agent toward unexplored regions.
    targets = goals if goals else collect_frontiers(known)

    if targets:
        distmap = dijkstra_cost_map(known, targets, rho=rho)

        accel = bounded_astar_first_accel(
            start_pos=pos,
            start_vel=vel,
            known=known,
            distmap=distmap,
            occupied={
                (int(p.x), int(p.y))
                for p in state.players
                if (p.x, p.y) != (int(pos[0]), int(pos[1]))
            },
            expansion_limit=300,
            w_speed=0.4,
            rho=rho,
        )

        if accel is not None:
            a = np.array(accel, dtype=int)

            # If we're already at our cap and the suggestion is “accelerate in the same direction”,
            # prefer to coast instead of building speed we cannot safely use.
            if speed >= vcap and np.all(a == np.sign(vel)):
                a = np.array([0, 0], dtype=int)

            if try_safe(known, pos, vel, a, mem, state.players):
                mem.note_state(pos, vel)
                return (int(a[0]), int(a[1]))

    # --- Fallback policy: safe and predictable ---
    # 1) Coast if that keeps us safe.
    if try_safe(known, pos, vel, np.array([0, 0]), mem, state.players):
        # 2) If under cap, gently add speed in our current direction.
        if speed + 1e-6 < vcap - 0.25:
            gentle = dir_vec
            if try_safe(known, pos, vel, gentle, mem, state.players):
                mem.note_state(pos, vel)
                return (int(gentle[0]), int(gentle[1]))

        mem.note_state(pos, vel)
        return (0, 0)

    # 3) Try a 90° steer to avoid immediate obstacles.
    for steer in (right_turn(dir_vec), left_turn(dir_vec)):
        if try_safe(known, pos, vel, steer, mem, state.players):
            mem.note_state(pos, vel)
            return (int(steer[0]), int(steer[1]))

    # 4) Brake straight down if nothing else passes the safety checks.
    brake = np.array([-np.sign(vel[0]), -np.sign(vel[1])], dtype=int)
    if try_safe(known, pos, vel, brake, mem, state.players):
        mem.set_forbidden(vel)
        mem.note_state(pos, vel)
        return (int(brake[0]), int(brake[1]))

    # 5) Component-wise brakes as last attempt (keep “no reverse” intact).
    for a in (
        np.array([-np.sign(vel[0]), 0], int),
        np.array([0, -np.sign(vel[1])], int),
    ):
        if try_safe(known, pos, vel, a, mem, state.players):
            mem.note_state(pos, vel)
            return (int(a[0]), int(a[1]))

    mem.note_state(pos, vel)
    return (0, 0)


# Safety filter:
#   This function checks whether a proposed acceleration is safe to execute.
#   It enforces:
#       - no reversing velocity axis,
#       - no entering forbidden directions (loop-breaking),
#       - no collisions with players,
#       - no crossing wall segments,
#       - no stepping outside the map.
#   This layer may reject accelerations proposed by the planner and is essential
#   for preventing crashes under fog and stochastic terrain.
#   This safety filtering is separate from the planning logic.


def try_safe(
    known: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    acc: np.ndarray,
    mem: Memory,
    players: List[Player],
) -> bool:
    """
    Central safety filter for any candidate acceleration:
      - Clamp to avoid reversing velocity in one step.
      - Reject if it steps outside bounds or into another player.
      - Reject if the straight segment crosses a wall.
      - Temporarily reject moving back into the recently forbidden direction.
    """
    a = sanitize_no_reverse(vel, acc)
    new_v = vel + a
    new_p = pos + new_v

    H, W = known.shape
    r, c = int(new_p[0]), int(new_p[1])

    # Avoid immediate backtracking for a few steps after a collision.
    if (
        np.linalg.norm(mem.forbidden_dir) > 0
        and np.dot(np.sign(new_v), -mem.forbidden_dir) > 0
    ):
        return False

    # Stay within world bounds and don't step onto another player's cell.
    if not (0 <= r < H and 0 <= c < W):
        return False

    if any((int(p.x), int(p.y)) == (r, c) for p in players):
        return False

    # End cell cannot be a wall (UNKNOWN is allowed).
    if int(known[r, c]) == -1:
        return False

    # Safety: avoid entering oil or sand too fast (Didn't really do anything in testing).
    if int(known[r, c]) in (4, 5):
        if np.linalg.norm(vel) > 2:
            return False

    # Segment must not cross a wall — we build a mask so valid_line checks only walls.
    wall_mask = np.where(known == -1, -1, 0)
    if not valid_line(wall_mask, pos, new_p):
        return False

    return True


# ==============================================================================
# Main loop
#   Read header, then handle per-turn observations and print only accelerations.
# ==============================================================================


def main():
    # Bruh
    print("READY", flush=True)
    circuit = read_initial_observation()

    H, W = circuit.track_shape

    # visible_track in State is just for convenience/visualization; knowledge lives in Memory.
    state: Optional[State] = State(
        circuit=circuit,
        visible_track=np.full((H, W), 3, dtype=int),
        players=[],
        agent=None,  # type: ignore
    )

    mem = Memory(H, W)

    while True:
        state = read_observation(state, mem)
        if state is None:
            return

        mem.step_index += 1

        ax, ay = choose_action(state, mem)
        print(f"{ax} {ay}", flush=True)


if __name__ == "__main__":
    main()
