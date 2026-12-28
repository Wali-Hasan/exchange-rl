"""Where does the time go? Spans per rank, a trace file for Perfetto, and a table per rank.

On each rank:                                    In the launching process, with the data() of all ranks:
    tracer = Tracer(rank)                            write_chrome("trace.json", datas)   # open in ui.perfetto.dev
    reducer = tracer.wrap(reducer)                   print(table(breakdown(datas)))
    train(env, cfg, reducer, hooks=tracer)
    return tracer.data()

Waiting against moving bytes. All ranks run on one machine and time.perf_counter_ns reads one clock shared by all
processes. A sum cannot finish on any rank before the last rank has started it. So in each sum, the time from a rank's own
start to the last rank's start is waiting for a slower rank, and the rest is the all-reduce itself. Two things to know: the
rest includes any time the operating system gave the core to someone else, and it says nothing about which link was slow.
"""
import json
import time

_now = time.perf_counter_ns

PACK, WAIT, MOVE = "all-reduce: pack", "all-reduce: wait for slowest", "all-reduce: move bytes"


class _Span:
    __slots__ = ("spans", "name", "start")

    def __init__(self, spans, name):
        self.spans, self.name = spans, name

    def __enter__(self):
        self.start = _now()

    def __exit__(self, *exc):
        self.spans.append((self.name, self.start, _now()))


class TracedReducer:
    """A reducer that notes when each sum started and ended, and how many bytes it had."""

    def __init__(self, reducer, sums):
        self.inner, self._sums = reducer, sums
        self.rank, self.world = reducer.rank, reducer.world

    def sum_(self, t):
        start = _now()
        self.inner.sum_(t)
        self._sums.append((start, _now(), 4 * t.numel()))
        return t

    def barrier(self):
        self.inner.barrier()

    def close(self):
        self.inner.close()


class Tracer:
    """Fits the `hooks` argument of ppo.train. Spans may nest. One thread."""

    def __init__(self, rank=0):
        self.rank = rank
        self.spans, self.sums, self.iterations = [], [], []
        self.start = _now()

    def span(self, name):
        return _Span(self.spans, name)

    def wrap(self, reducer):
        return TracedReducer(reducer, self.sums)

    def on_iteration(self, it, policy, stats):
        self.iterations.append((_now(), dict(stats)))

    def data(self):
        """Everything recorded, as plain picklable data. Times are perf_counter_ns."""
        return {"rank": self.rank, "start": self.start, "end": _now(), "spans": self.spans, "sums": self.sums,
                "iterations": self.iterations}


def split_sums(datas):
    """For each rank, for each sum: (start, last rank's start or own end if earlier, end, which rank was last)."""
    counts = {len(d["sums"]) for d in datas}
    if len(counts) != 1:
        raise ValueError(f"ranks recorded different numbers of sums: {sorted(counts)}")
    out = [[] for _ in datas]
    for same in zip(*(d["sums"] for d in datas)):
        last = max(range(len(same)), key=lambda i: same[i][0])
        for mine, (start, end, _) in zip(out, same):
            mine.append((start, min(max(same[last][0], start), end), end, datas[last]["rank"]))
    return out


def _exclusive(spans):
    """(name, start, end) -> (name, start, end, time inside nested spans)."""
    out, stack = [], []
    for name, start, end in sorted(spans, key=lambda s: (s[1], -s[2])):
        while stack and stack[-1][2] <= start:
            stack.pop()
        item = [name, start, end, 0]
        if stack:
            stack[-1][3] += end - start
        stack.append(item)
        out.append(item)
    return out


def breakdown(datas, skip=0):
    """Seconds per phase for each rank, after leaving out the first `skip` iterations (warm-up).

    Every nanosecond is counted once: a nested span is taken out of the one around it, and "other" is what no span covers.
    So each rank's phases add up to its "wall".
    """
    out = []
    for d, sums in zip(datas, split_sums(datas)):
        begin = d["iterations"][skip - 1][0] if skip else d["start"]
        finish = d["iterations"][-1][0] if d["iterations"] else d["end"]
        spans = [s for s in d["spans"] if s[1] >= begin and s[2] <= finish]
        for start, all_in, end, _ in sums:
            if start >= begin and end <= finish:
                spans += [(WAIT, start, all_in), (MOVE, all_in, end)]
        row = {}
        for name, start, end, inside in _exclusive(spans):
            name = PACK if name == "all-reduce" else name
            row[name] = row.get(name, 0) + end - start - inside
        wall = finish - begin
        row["other"] = wall - sum(row.values())
        out.append({"rank": d["rank"], "wall": wall / 1e9, **{k: v / 1e9 for k, v in row.items()}})
    return out


def table(rows):
    """The breakdown as text: one line per phase, one column per rank, with the share of the wall time."""
    total = lambda k: sum(r.get(k, 0) for r in rows)
    names = sorted((k for k in {k for r in rows for k in r} - {"rank", "wall", "other"} if total(k) > 0), key=lambda k: -total(k))
    lines = [f"{'seconds':<30}" + "".join(f"{'rank ' + str(r['rank']):>16}" for r in rows)]
    for name in names + ["other", "wall"]:
        lines.append(f"{name:<30}" + "".join(
            f"{r.get(name, 0):>9.3f} {100 * r.get(name, 0) / r['wall'] if r['wall'] else 0:>5.1f}%" for r in rows))
    return "\n".join(lines)


def per_iteration(datas):
    """One record per training iteration: the training stats next to what the machine did in it, averaged over ranks."""
    splits = split_sums(datas)
    out = []
    for i, (_, stats) in enumerate(datas[0]["iterations"]):
        wall = wait = move = 0
        for d, sums in zip(datas, splits):
            begin = d["iterations"][i - 1][0] if i else d["start"]
            finish = d["iterations"][i][0]
            wall += finish - begin
            for start, all_in, end, _ in sums:
                if begin <= start < finish:
                    wait += all_in - start
                    move += end - all_in
        k = len(datas) * 1e9
        out.append({**stats, "seconds": wall / k, "wait_seconds": wait / k, "move_seconds": move / k})
    return out


def chrome_trace(datas):
    """Chrome trace event format: one row per rank, times in microseconds from the earliest start."""
    zero = min(d["start"] for d in datas)
    us = lambda t: (t - zero) / 1000
    events = [{"ph": "M", "pid": 0, "name": "process_name", "args": {"name": "training"}}]
    for d, sums in zip(datas, split_sums(datas)):
        row = {"pid": 0, "tid": d["rank"]}
        events.append({"ph": "M", **row, "name": "thread_name", "args": {"name": f"rank {d['rank']}"}})
        events.append({"ph": "M", **row, "name": "thread_sort_index", "args": {"sort_index": d["rank"]}})
        for name, start, end in d["spans"]:
            events.append({"ph": "X", **row, "name": name, "cat": "phase", "ts": us(start), "dur": (end - start) / 1000})
        for (start, all_in, end, last), (_, _, size) in zip(sums, d["sums"]):
            if all_in > start:
                events.append({"ph": "X", **row, "name": f"wait for rank {last}", "cat": "wait", "ts": us(start),
                               "dur": (all_in - start) / 1000})
            events.append({"ph": "X", **row, "name": "move bytes", "cat": "move", "ts": us(all_in),
                           "dur": (end - all_in) / 1000, "args": {"bytes": size}})
    for t, stats in datas[0]["iterations"]:
        if "episode_reward" in stats:
            events.append({"ph": "C", "pid": 0, "name": "episode reward", "ts": us(t),
                           "args": {"reward": stats["episode_reward"]}})
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def write_chrome(path, datas):
    with open(path, "w") as f:
        json.dump(chrome_trace(datas), f, allow_nan=False)
