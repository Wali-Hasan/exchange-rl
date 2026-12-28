"""Run a function on K local processes and collect the results.

    def work(ctx, x):                 # must be importable: defined at the top level of a module
        reducer = ctx.ring()
        ...
        return something              # anything that pickles

    if __name__ == "__main__":
        results = launch(work, 4, x)  # a list, one per rank

If a rank raises or dies, the others are killed and LaunchError carries its traceback. Nothing is left running: not after
an error, not after Ctrl-C, and not if the launching process itself is killed, because every worker watches it.

Ports: the launcher opens a listening socket on a free port chosen by the system and hands the socket itself to rank 0. The
port is never released in between, so no other program can take it.
"""
import multiprocessing as mp
from multiprocessing.connection import wait
import os
import pickle
import signal
import socket
import threading
import time
import traceback


class LaunchError(RuntimeError):
    """A rank failed. `rank` is the one that failed first, `reasons` has a line or a traceback for each failed rank."""

    def __init__(self, message, rank, reasons):
        super().__init__(message)
        self.rank, self.reasons = rank, reasons


class Context:
    """What a worker knows: its rank, the number of ranks, and how to reach the others."""

    def __init__(self, rank, world, meetings):
        self.rank, self.world = rank, world
        self._meetings = list(meetings)  # (port, listening socket or None)

    def _reducer(self, kind, timeout):
        if not self._meetings:
            raise RuntimeError("no meeting point left: pass a larger `reducers` to launch()")
        port, listener = self._meetings.pop(0)
        return kind(self.rank, self.world, port, timeout, listener)

    def ring(self, timeout=60.0):
        """A RingReducer over all ranks. Every rank must make its reducers in the same order."""
        from .ring import RingReducer
        return self._reducer(RingReducer, timeout)

    def gloo(self, timeout=60.0):
        from .ring import GlooReducer
        return self._reducer(GlooReducer, timeout)


def _follow_parent():
    wait([mp.parent_process().sentinel])
    os._exit(1)


def _is_echo(error):
    """Did this rank only fail because another one went away?"""
    from ._ring import RingPeerLost
    text = str(error).lower()
    return isinstance(error, (RingPeerLost, ConnectionError)) or "connection closed" in text or "connection reset" in text


def _worker(conn, fn, rank, world, meetings, threads, args):
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches the launcher, which stops everybody
    threading.Thread(target=_follow_parent, daemon=True).start()
    try:
        import torch
        torch.set_num_threads(threads)
        message = ("done", fn(Context(rank, world, meetings), *args))
        data = pickle.dumps(message)
    except BaseException as error:
        # Sent while the exception still holds the reducer open, so the cause is on its way before the others notice.
        data = pickle.dumps(("failed", time.perf_counter(), _is_echo(error), traceback.format_exc()))
    conn.send_bytes(data)
    conn.close()


def launch(fn, world, *args, reducers=1, timeout=None, threads=1):
    """fn(context, *args) on `world` new processes. Returns the list of results in rank order.

    reducers: how many reducers each rank will make. threads: torch and BLAS threads per process.
    timeout: seconds for everything, then the workers are killed and TimeoutError is raised.
    """
    spawn = mp.get_context("spawn")  # torch and threads do not survive fork
    listeners = [socket.create_server(("127.0.0.1", 0), backlog=128) for _ in range(reducers)]
    ports = [s.getsockname()[1] for s in listeners]
    procs, conns = [], []
    limits = {k: str(threads) for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    saved = {k: os.environ.get(k) for k in limits}
    deadline = None if timeout is None else time.monotonic() + timeout
    try:
        os.environ.update(limits)  # read when the libraries load, so before the process starts
        for rank in range(world):
            ours, theirs = spawn.Pipe(duplex=False)
            conns.append(ours)
            meetings = [(port, s if rank == 0 else None) for port, s in zip(ports, listeners)]
            p = spawn.Process(target=_worker, args=(theirs, fn, rank, world, meetings, threads, args),
                              name=f"rank {rank}", daemon=True)
            p.start()
            procs.append(p)
            theirs.close()
        for s in listeners:
            s.close()
        return _collect(procs, conns, deadline, timeout)
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        for s in listeners:
            s.close()
        for p in procs:
            p.kill()
        for p in procs:
            p.join()
        for c in conns:
            c.close()


def _collect(procs, conns, deadline, timeout):
    results, failures = {}, {}  # failures: rank -> (is an echo, time, text)
    grace = None                # after the first failure, a moment to see whether another rank was the cause
    while len(results) + len(failures) < len(procs):
        now = time.monotonic()
        if grace is not None and now >= grace:
            break
        if deadline is not None and now >= deadline:
            left = [r for r in range(len(procs)) if r not in results and r not in failures]
            if failures:
                break
            raise TimeoutError(f"ranks {left} still running after {timeout} s, killed")
        limit = min((t for t in (grace, deadline) if t is not None), default=None)
        open_ranks = [r for r in range(len(procs)) if r not in results and r not in failures]
        # A dead worker closes its end, so waiting on the pipes is enough.
        ready = wait([conns[r] for r in open_ranks], None if limit is None else limit - now)
        for r in open_ranks:
            if conns[r] not in ready:
                continue
            try:
                message = pickle.loads(conns[r].recv_bytes())
            except EOFError:
                procs[r].join(5)
                code = procs[r].exitcode
                how = f"killed by {signal.Signals(-code).name}" if code and code < 0 else f"exit code {code}"
                failures[r] = (False, -1.0, f"died without a traceback, {how}")
            else:
                if message[0] == "done":
                    results[r] = message[1]
                else:
                    failures[r] = (message[2], message[1], message[3])
        if failures and grace is None:
            grace = time.monotonic() + 0.5
    if failures:
        first = min(failures, key=lambda r: failures[r][:2])
        reasons = {r: f[2] for r, f in sorted(failures.items())}
        others = "".join(f"\nrank {r} then failed: {text.strip().splitlines()[-1]}"
                         for r, text in reasons.items() if r != first)
        raise LaunchError(f"rank {first} failed, the other ranks were stopped.\n{reasons[first].strip()}{others}",
                          first, reasons)
    for p in procs:
        p.join(10)
    return [results[r] for r in range(len(procs))]
