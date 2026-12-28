"""The simulator in plain Python: the same episodes as the C++ one, number for number, for the same seed.

It is the correctness check for the C++ simulator and the baseline for its speed. One loop over slots, one small
object per episode. Random numbers are made in blocks with numpy, so they cost about what random.random() does.
"""
from bisect import bisect_right
from dataclasses import dataclass
import math

import numpy as np

_M64 = 2**64 - 1
_STEP = 0x9E3779B97F4A7C15


# ---- configuration, shared with sim.py ----

@dataclass(frozen=True)
class ToyConfig:
    """The toy problem in SPEC.md."""
    A: float = 1.5
    k: float = 1.5
    dt: float = 0.1
    T: int = 100
    Q: int = 5
    phi: float = 0.05
    d: float = 0.1
    n_actions: int = 21

    def __post_init__(self):
        for name in ("A", "k", "dt", "phi", "d"):
            _check(math.isfinite(getattr(self, name)) and getattr(self, name) >= 0, f"{name} must be finite and >= 0")
        for name in ("T", "Q", "n_actions"):
            _check(1 <= getattr(self, name) <= 1_000_000, f"{name} must be in 1..1000000")


@dataclass(frozen=True)
class BookConfig:
    """The order book problem. include/exrl/book_env.hpp says what each number means."""
    T: int = 200
    n_actions: int = 6
    size: int = 2
    cap: int = 10
    phi: float = 0.01
    limit_rate: float = 8.0
    noise_rate: float = 2.0
    informed_rate: float = 1.0
    news_rate: float = 0.5
    cancel_rate: float = 0.2
    half_spread: float = 1.0
    depth_decay: float = 0.25
    news_size: float = 1.5
    limit_size: int = 4
    noise_size: int = 4
    informed_size: int = 8

    def __post_init__(self):
        for low, high, names in (
            (1, 1_000_000, "T"), (2, 64, "n_actions"), (1, 100_000, "cap"), (1, self.cap, "size"), (0, 1e9, "phi"),
            (0, 100, "limit_rate noise_rate informed_rate news_rate"), (1e-6, 1, "cancel_rate depth_decay"),
            (0, 16, "half_spread news_size"), (1, 1000, "limit_size noise_size informed_size"),
        ):
            for name in names.split():
                _check(low <= getattr(self, name) <= high, f"{name} must be in {low}..{high}")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


# ---- random numbers ----

def _mix(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def uniforms(seed, slot, block=512):
    """The uniforms in [0, 1) of one slot, forever: SplitMix64, as in rng.hpp."""
    state = _mix((_mix((seed + _STEP) & _M64) + slot * 0xD1342543DE82EF95) & _M64)
    steps = np.arange(1, block + 1, dtype=np.uint64) * np.uint64(_STEP)
    while True:
        z = steps + np.uint64(state)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z ^= z >> np.uint64(31)
        yield from ((z >> np.uint64(11)) * 2.0**-53).tolist()
        state = (state + block * _STEP) & _M64


# ---- a batch of episodes ----

class _VecEnv:
    """The environment interface over a list of episode objects with reset() and step(bid, ask)."""

    def __init__(self, n, n_threads, seed, first_slot, make_slot):
        _check(n >= 1, "n must be >= 1")
        _check(n_threads == 1, "the Python simulator runs on one thread")
        _check(0 <= seed <= _M64 and 0 <= first_slot <= _M64, "seed and first_slot must fit in 64 bits, unsigned")
        self.n = n
        self.slots = [make_slot(uniforms(seed, first_slot + i).__next__) for i in range(n)]
        self._ready = False

    def reset(self):
        self._ready = True
        return np.array([s.reset() for s in self.slots], dtype=np.float32)

    def step(self, action):
        action = np.asarray(action)
        if not self._ready:
            raise RuntimeError("call reset() before step()")
        if action.dtype != np.int32 or action.shape != (self.n, 2):
            raise TypeError("action must be int32 with shape [n, 2]")
        if action.min() < 0 or action.max() >= self.n_actions:
            raise ValueError(f"actions must be in 0..{self.n_actions - 1}")
        obs, reward, done = zip(*[s.step(bid, ask) for s, (bid, ask) in zip(self.slots, action.tolist())])
        return np.array(obs, np.float32), np.array(reward, np.float32), np.array(done, np.uint8)


# ---- toy environment ----

class _ToySlot:
    def __init__(self, uniform, cfg, delta, fill, penalty):
        self.uniform, self.delta, self.fill, self.penalty = uniform, delta, fill, penalty
        self.Q, self.T = cfg.Q, cfg.T

    def reset(self):
        self.q = self.t = 0
        return 0.0, 1.0

    def step(self, bid, ask):
        q = self.q
        buy = self.uniform() < self.fill[bid] and q < self.Q
        sell = self.uniform() < self.fill[ask] and q > -self.Q
        reward = (self.delta[bid] if buy else 0.0) + (self.delta[ask] if sell else 0.0) - self.penalty[abs(q)]
        self.q = q = q + buy - sell
        self.t += 1
        if self.t == self.T:
            return self.reset(), reward, True
        return (q / self.Q, 1.0 - self.t / self.T), reward, False


class ToyEnv(_VecEnv):
    obs_dim = 2

    def __init__(self, n, n_threads=1, seed=0, first_slot=0, **config):
        self.config = c = ToyConfig(**config)
        self.n_actions, self.horizon = c.n_actions, c.T
        delta = [a * c.d for a in range(c.n_actions)]
        fill = [1.0 - math.exp(-c.A * math.exp(-c.k * x) * c.dt) for x in delta]
        penalty = [c.phi * (q * q) * c.dt for q in range(c.Q + 1)]
        super().__init__(n, n_threads, seed, first_slot, lambda u: _ToySlot(u, c, delta, fill, penalty))


# ---- order book environment. The model is described in include/exrl/book_env.hpp ----

BUY, SELL = 0, 1
_TICK = 256          # the fair value is an integer in 1/256 tick
_MAX_PRICE = 255
_MAX_PER_SIDE, _MIN_PER_SIDE, _START_PER_SIDE = 32, 3, 12
_DEPTH_TICKS = 12
_AGENT_BID, _AGENT_ASK, _TAKER = -1, -2, -3  # background orders count up from 0


class Book:
    """Price-time priority. Each side maps a price to its queue, a dict from order id to quantity in arrival order."""

    def __init__(self):
        self.sides = {}, {}
        self.where = {}  # id -> (side, price)

    def best_bid(self):
        return max(self.sides[BUY], default=None)

    def best_ask(self):
        return min(self.sides[SELL], default=None)

    def depth(self, side, price):
        return sum(self.sides[side].get(price, {}).values())

    def cancel(self, order):
        if order not in self.where:
            return False
        side, price = self.where.pop(order)
        levels = self.sides[side]
        del levels[price][order]
        if not levels[price]:
            del levels[price]
        return True

    def trade(self, side, limit, qty):
        """Match against the other side up to the limit price, None for no limit. Returns the quantity left and the
        fills: (maker, price, quantity, maker is done)."""
        levels, fills = self.sides[1 - side], []
        while qty and levels:
            price = min(levels) if side == BUY else max(levels)
            if limit is not None and (price > limit if side == BUY else price < limit):
                break
            queue = levels[price]
            while qty and queue:
                maker, resting = next(iter(queue.items()))
                if resting > qty:
                    queue[maker] = resting - qty
                    fills.append((maker, price, qty, False))
                    qty = 0
                else:
                    del queue[maker], self.where[maker]
                    fills.append((maker, price, resting, True))
                    qty -= resting
            if not queue:
                del levels[price]
        return qty, fills

    def rest(self, order, side, price, qty):
        self.sides[side].setdefault(price, {})[order] = qty
        self.where[order] = side, price


class _BookTables:
    """What all slots share."""

    def __init__(self, c):
        self.half_spread = int(c.half_spread * _TICK + 0.5)
        self.news = int(c.news_size * _TICK + 0.5)
        margin = (_DEPTH_TICKS + 1) * _TICK + self.half_spread
        self.fair_min, self.fair_max = margin, _MAX_PRICE * _TICK - margin

        self.cancel_below = c.cancel_rate * (2 * _MAX_PER_SIDE)
        self.places_per_unit = 1.0 / c.cancel_rate
        self.limit_below = self.cancel_below + c.limit_rate
        self.noise_below = self.limit_below + c.noise_rate
        self.informed_below = self.noise_below + c.informed_rate
        self.total_rate = self.informed_below + c.news_rate

        self.events_cdf = []
        total = term = math.exp(-self.total_rate)
        k = 1
        while k <= self.total_rate or term > 1e-18:
            self.events_cdf.append(total)
            term *= self.total_rate / k
            total += term
            k += 1
        self.events_cdf.append(1.0)

        self.depth_cdf = []
        beyond = 1.0
        for _ in range(_DEPTH_TICKS - 1):
            beyond *= 1.0 - c.depth_decay
            self.depth_cdf.append(1.0 - beyond)


class _BookSlot:
    def __init__(self, uniform, cfg, tables):
        self.uniform, self.cfg, self.tables = uniform, cfg, tables
        self.next_order = 0

    @property
    def wealth(self):
        return self.cash * _TICK + self.inventory * self.fair

    def reset(self):
        self.book = Book()
        self.live = [], []  # ids of the background orders resting on each side
        self.fair = (_MAX_PRICE + 1) // 2 * _TICK + int(self.uniform() * _TICK)
        self.inventory = self.cash = self.t = self.flow = self.bought = 0
        self.flow_avg = self.move_avg = 0.0
        for _ in range(_START_PER_SIDE):
            self.add_passive(BUY)
            self.add_passive(SELL)
        self.mid2 = self.last_mid2 = self.book.best_bid() + self.book.best_ask()
        return self.observe()

    def step(self, bid, ask):
        before = self.wealth
        self.flow = self.bought = 0
        self.quote(bid, ask)
        for _ in range(bisect_right(self.tables.events_cdf, self.uniform())):
            self.event()
        self.book.cancel(_AGENT_BID)
        self.book.cancel(_AGENT_ASK)
        reward = (self.wealth - before) / _TICK - self.cfg.phi * (self.inventory * self.inventory)
        self.t += 1
        if self.t == self.cfg.T:
            return self.reset(), reward, True
        self.last_mid2, self.mid2 = self.mid2, self.book.best_bid() + self.book.best_ask()
        self.flow_avg += (self.flow - self.flow_avg) * 0.25
        self.move_avg += ((self.mid2 - self.last_mid2) * 0.5 - self.move_avg) * 0.25
        return self.observe(), reward, False

    def observe(self):
        book, c = self.book, self.cfg
        bid, ask = book.best_bid(), book.best_ask()
        bid0, ask0 = book.depth(BUY, bid), book.depth(SELL, ask)
        bids = bid0 + book.depth(BUY, bid - 1) + book.depth(BUY, bid - 2)
        asks = ask0 + book.depth(SELL, ask + 1) + book.depth(SELL, ask + 2)
        return (
            self.inventory / c.cap,
            1.0 - self.t / c.T,
            (ask - bid) / 4.0,
            (bid0 - ask0) / (bid0 + ask0),
            (bids - asks) / (bids + asks),
            bid0 / 10.0,
            ask0 / 10.0,
            self.flow / 10.0,
            self.flow_avg / 10.0,
            (self.mid2 - self.last_mid2) / 4.0,
            self.move_avg,
            self.bought / c.size,
        )

    def quote(self, bid, ask):
        c, book = self.cfg, self.book
        none = c.n_actions - 1
        bid_price, ask_price = book.best_bid() - bid, book.best_ask() + ask
        if bid != none and self.inventory + c.size <= c.cap and bid_price >= 0:
            book.rest(_AGENT_BID, BUY, bid_price, c.size)
        if ask != none and self.inventory - c.size >= -c.cap and ask_price <= _MAX_PRICE:
            book.rest(_AGENT_ASK, SELL, ask_price, c.size)

    def event(self):
        tables, uniform = self.tables, self.uniform
        x = uniform() * tables.total_rate
        if x < tables.cancel_below:
            side, place = divmod(min(int(x * tables.places_per_unit), 2 * _MAX_PER_SIDE - 1), _MAX_PER_SIDE)
            if place >= len(self.live[side]):
                return
            order = self.live[side][place]
            self.book.cancel(order)
            self.drop(side, order)
        elif x < tables.limit_below:
            side = self.random_side()
            if len(self.live[side]) < _MAX_PER_SIDE:
                self.add_limit(side, self.limit_price(side))
        elif x < tables.noise_below:
            side = self.random_side()
            self.settle(side, self.book.trade(side, None, 1 + int(uniform() * self.cfg.noise_size))[1])
        elif x < tables.informed_below:
            self.informed()
        else:
            jump = int(uniform() * (2 * tables.news + 1)) - tables.news
            self.fair = min(max(self.fair + jump, tables.fair_min), tables.fair_max)
            return
        while len(self.live[BUY]) < _MIN_PER_SIDE:
            self.add_passive(BUY)
        while len(self.live[SELL]) < _MIN_PER_SIDE:
            self.add_passive(SELL)

    def random_side(self):
        return BUY if self.uniform() < 0.5 else SELL

    def limit_price(self, side):
        depth = bisect_right(self.tables.depth_cdf, self.uniform())
        if side == BUY:
            return (self.fair - self.tables.half_spread) // _TICK - depth
        return -(-(self.fair + self.tables.half_spread) // _TICK) + depth

    def add_limit(self, side, price):
        qty = 1 + int(self.uniform() * self.cfg.limit_size)
        left, fills = self.book.trade(side, price, qty)
        if left:
            self.book.rest(self.next_order, side, price, left)
            self.live[side].append(self.next_order)
            self.next_order += 1
        self.settle(side, fills)

    def add_passive(self, side):
        price = self.limit_price(side)
        if side == BUY:
            best = self.book.best_ask()
            price = price if best is None else min(price, best - 1)
        else:
            best = self.book.best_bid()
            price = price if best is None else max(price, best + 1)
        self.add_limit(side, price)

    def informed(self):
        below, above = self.fair // _TICK, -(-self.fair // _TICK)
        if self.book.best_ask() <= below:
            side, limit = BUY, below
        elif self.book.best_bid() >= above:
            side, limit = SELL, above
        else:
            return
        self.settle(side, self.book.trade(side, limit, 1 + int(self.uniform() * self.cfg.informed_size))[1])

    def drop(self, side, order):
        """Take an order off the live list by moving the last one into its place."""
        live = self.live[side]
        place = live.index(order)
        last = live.pop()
        if place < len(live):
            live[place] = last

    def settle(self, taker_side, fills):
        sign = 1 if taker_side == BUY else -1
        for maker, price, qty, done in fills:
            self.flow += sign * qty
            if maker < 0:
                got = qty if maker == _AGENT_BID else -qty
                self.inventory += got
                self.bought += got
                self.cash -= got * price
            elif done:
                self.drop(1 - taker_side, maker)

    def state(self):
        """What is inside, the hidden fair value included. Same as BookEnv.state in sim.py."""
        bids, asks = (sorted((p, sum(q.values())) for p, q in side.items()) for side in self.book.sides)
        return dict(fair=self.fair / _TICK, cash=self.cash, inventory=self.inventory, t=self.t,
                    orders=len(self.book.where), bids=bids[::-1], asks=asks)


class BookEnv(_VecEnv):
    obs_dim = 12

    def __init__(self, n, n_threads=1, seed=0, first_slot=0, **config):
        self.config = c = BookConfig(**config)
        self.n_actions, self.horizon = c.n_actions, c.T
        tables = _BookTables(c)
        super().__init__(n, n_threads, seed, first_slot, lambda u: _BookSlot(u, c, tables))

    def state(self, slot):
        return self.slots[slot].state()
