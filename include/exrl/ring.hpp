// Ring all-reduce (float32 sum) between processes on one machine, over TCP on 127.0.0.1.
//
// The buffer is cut into `world` segments. Each rank only sends to the next rank and receives from the previous one:
//   reduce-scatter (world - 1 steps): receive a segment, add your own values, pass it on;
//   all-gather     (world - 1 steps): receive a finished segment, store it, pass it on.
// Every segment is summed once, along one path, and then copied, so all ranks end with the same bits. The order of the
// additions depends only on the position in the buffer and on `world`, so a repeated run gives the same bits too.
//
// What a rank sends in step s + 1 is exactly what it received in step s. So the bytes it sends are its own first segment
// followed by the bytes it receives, and one rule covers the whole operation:
//     sent <= size of my first segment + bytes received and added so far.
// One loop moves both directions with non-blocking sockets. A rank never waits to send before it is willing to receive,
// so buffers larger than the socket buffers cannot deadlock, and a segment is forwarded while it is still arriving.
//
// In place is safe: the final value of a byte can only come back after this rank's own value for it went around the ring.
//
// Failure: a dead neighbour shows up as a closed connection. The rank that sees it closes its own connections before it
// throws, so the error travels around the ring and nobody hangs. A peer that is alive but stuck is caught by the timeout,
// which counts time without any byte moving.
#pragma once
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace exrl {

struct RingError : std::runtime_error { using std::runtime_error::runtime_error; };
struct RingPeerLost : RingError { using RingError::RingError; };   // a neighbour died, or closed after its own error
struct RingTimeout : RingError { using RingError::RingError; };

namespace detail {

class Socket {   // owns one file descriptor
 public:
  Socket() = default;
  explicit Socket(int fd) : fd_(fd) {}
  Socket(Socket&& o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
  Socket& operator=(Socket&& o) noexcept { if (this != &o) { reset(); fd_ = std::exchange(o.fd_, -1); } return *this; }
  ~Socket() { reset(); }
  void reset() { if (fd_ >= 0) ::close(fd_); fd_ = -1; }
  int fd() const { return fd_; }
  explicit operator bool() const { return fd_ >= 0; }
 private:
  int fd_ = -1;
};

using Clock = std::chrono::steady_clock;

inline std::string sys_error(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

inline void prepare(int fd) {   // non-blocking, close on exec, no delay, no SIGPIPE
  if (::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL) | O_NONBLOCK) < 0 || ::fcntl(fd, F_SETFD, FD_CLOEXEC) < 0)
    throw RingError(sys_error("fcntl"));
  int one = 1, size = 1 << 20;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
  ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &size, sizeof size);   // hints: smaller buffers only cost speed
  ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof size);
}
#ifdef MSG_NOSIGNAL
inline constexpr int kSendFlags = MSG_NOSIGNAL;
#else
inline constexpr int kSendFlags = 0;
#endif

inline sockaddr_in localhost(uint16_t port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  return a;
}

inline Socket listen_on(uint16_t port) {   // 0 picks a free port
  Socket s(::socket(AF_INET, SOCK_STREAM, 0));
  if (!s) throw RingError(sys_error("socket"));
  prepare(s.fd());
  int one = 1;
  ::setsockopt(s.fd(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a = localhost(port);
  if (::bind(s.fd(), reinterpret_cast<sockaddr*>(&a), sizeof a) < 0)
    throw RingError(sys_error(("bind 127.0.0.1:" + std::to_string(port)).c_str()));
  if (::listen(s.fd(), 128) < 0) throw RingError(sys_error("listen"));
  return s;
}

inline uint16_t port_of(int fd) {
  sockaddr_in a{};
  socklen_t n = sizeof a;
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n) < 0) throw RingError(sys_error("getsockname"));
  return ntohs(a.sin_port);
}

inline bool temporary(int e) { return e == EAGAIN || e == EWOULDBLOCK || e == EINTR; }

}  // namespace detail

class Ring {
 public:
  struct Stats {
    uint64_t ops = 0, bytes_sent = 0, bytes_received = 0;
    uint64_t total_ns = 0;     // time inside all_reduce
    uint64_t blocked_ns = 0;   // the part of it asleep in poll(), when no byte could move
  };
  using Idle = std::function<void()>;   // called at least every 100 ms while waiting; may throw to give up

  // Rank 0 listens on `port`, or on `listen_fd` if given: an already listening socket, which this object takes over.
  // The other ranks connect to `port`, in any order, before or after rank 0 is up. `timeout` is in seconds, for the whole
  // setup and later for the longest time without progress inside an operation.
  Ring(int rank, int world, int port, double timeout = 60, int listen_fd = -1, Idle idle = {})
      : rank_(rank), world_(world), idle_(std::move(idle)) {
    detail::Socket given(listen_fd);
    if (world < 1 || world > 1024 || rank < 0 || rank >= world)
      throw RingError("bad rank " + std::to_string(rank) + " for world " + std::to_string(world));
    if (!(timeout > 0 && timeout < 1e8)) throw RingError("timeout must be positive");
    timeout_ = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(timeout));
    if (world == 1) return;
    if (port < 1 || port > 65535) throw RingError("bad port " + std::to_string(port));
    connect_ring(static_cast<uint16_t>(port), std::move(given));
    scratch_.reset(new float[kScratch / 4]);
  }
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;

  int rank() const { return rank_; }
  int world() const { return world_; }
  const Stats& stats() const { return stats_; }
  void close() { next_.reset(); prev_.reset(); state_ = "closed"; }

  // Replace x[0..n) by its sum over all ranks. Every rank must call this with the same n, in the same order.
  // One caller at a time. After an exception the ring is broken and x holds partial sums.
  void all_reduce(float* x, size_t n) {
    if (!state_.empty()) throw RingError(me() + "the ring is " + state_);
    if (world_ == 1 || n == 0) return;
    const auto start = Clock::now();
    try {
      run(x, n);
    } catch (...) {
      close();   // the neighbours see this and fail too, instead of waiting
      state_ = "broken by an earlier error";
      throw;
    }
    ++stats_.ops;
    stats_.total_ns += ns(Clock::now() - start);
  }

  void barrier() {   // nobody can finish a sum before everybody has started it
    float one = 1;
    all_reduce(&one, 1);
  }

 private:
  using Clock = detail::Clock;
  using Socket = detail::Socket;
  static constexpr size_t kScratch = 256 << 10;     // bytes added at a time: fits in L2
  static constexpr size_t kMaxSend = 256 << 10;     // so one direction cannot starve the other
  static constexpr auto kSpin = std::chrono::microseconds(30);   // about what a sleep and a wake-up cost
  static constexpr uint32_t kMagic = 0x52494e47;

  struct Hello { uint32_t magic, world, rank, port; };                      // to rank 0
  struct Welcome { uint32_t magic, status; uint64_t job; };                 // from rank 0, then uint32_t ports[world]
  struct Link { uint32_t magic, rank; uint64_t job; };                      // first bytes on a ring connection
  struct Header { uint32_t magic, seq; uint64_t bytes; };                   // before every operation
  enum Status : uint32_t { kOk = 0, kMissing = 1, kMismatch = 2 };

  static uint64_t ns(Clock::duration d) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
  }
  std::string me() const { return "rank " + std::to_string(rank_) + ": "; }
  int next() const { return (rank_ + 1) % world_; }
  int prev() const { return (rank_ + world_ - 1) % world_; }
  double seconds() const { return std::chrono::duration<double>(timeout_).count(); }
  [[noreturn]] void lost(int peer, const char* when) const {
    throw RingPeerLost(me() + "lost the connection to rank " + std::to_string(peer) + " " + when +
                       ": it died, or closed after an error of its own");
  }

  // Sleep until a descriptor is ready or the deadline passes (false). Wakes every 100 ms to call idle_.
  bool wait(pollfd* p, nfds_t n, Clock::time_point deadline) const {
    for (;;) {
      const auto left = deadline - Clock::now();
      if (left <= Clock::duration::zero()) return false;
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(left).count() + 1;
      const int r = ::poll(p, n, static_cast<int>(std::min<long long>(ms, 100)));
      if (r > 0) return true;
      if (r < 0 && errno != EINTR) throw RingError(me() + detail::sys_error("poll"));
      if (idle_) idle_();
    }
  }

  // ---- the operation -------------------------------------------------------------------------------------------------

  void run(float* x, size_t n) {
    const size_t w = static_cast<size_t>(world_), r = static_cast<size_t>(rank_);
    char* const base = reinterpret_cast<char*>(x);
    auto seg_begin = [&](size_t s) { return 4 * (s * (n / w) + std::min(s, n % w)); };   // in bytes
    auto seg_size = [&](size_t s) { return seg_begin(s + 1) - seg_begin(s); };
    const size_t steps = 2 * (w - 1), adding = w - 1;
    // Segment sent in step s. Received in step s: the one sent in step s + 1.
    auto seg_at = [&](size_t s) { return (r + 2 * w - s) % w; };
    size_t total_send = 0, total_recv = 0;
    for (size_t s = 0; s < steps; ++s) {
      total_send += seg_size(seg_at(s));
      total_recv += seg_size(seg_at(s + 1));
    }
    const size_t first = seg_size(seg_at(0));

    const Header mine{kMagic, seq_++, 4 * n};
    Header theirs{};
    size_t hs = 0, hr = 0;                         // header bytes sent, received
    size_t sent = 0, sstep = 0, soff = 0;          // payload: total, step, offset in the step's segment
    size_t done = 0, rstep = 0, roff = 0;          // the same for bytes received and applied
    size_t carry = 0;                              // bytes of an incomplete float at the front of scratch
    char* const scratch = reinterpret_cast<char*>(scratch_.get());

    auto skip_empty = [&] {
      while (sstep < steps && soff == seg_size(seg_at(sstep))) { ++sstep; soff = 0; }
      while (rstep < steps && roff == seg_size(seg_at(rstep + 1))) { ++rstep; roff = 0; }
    };
    skip_empty();
    auto deadline = Clock::now() + timeout_;

    while (hs < sizeof mine || hr < sizeof theirs || sent < total_send || done < total_recv) {
      bool moved = false;

      const size_t ready = std::min(total_send, first + done) - sent;
      if (hs < sizeof mine || ready > 0) {
        iovec v[2];
        int k = 0;
        if (hs < sizeof mine) v[k++] = {const_cast<char*>(reinterpret_cast<const char*>(&mine)) + hs, sizeof mine - hs};
        if (ready > 0) {
          const size_t s = seg_at(sstep);
          v[k++] = {base + seg_begin(s) + soff, std::min({ready, seg_size(s) - soff, kMaxSend})};
        }
        msghdr m{};
        m.msg_iov = v;
        m.msg_iovlen = k;
        const ssize_t got = ::sendmsg(next_.fd(), &m, detail::kSendFlags);
        if (got < 0) {
          if (!detail::temporary(errno)) lost(next(), "while sending");
        } else if (got > 0) {
          moved = true;
          size_t b = static_cast<size_t>(got);
          const size_t h = std::min(b, sizeof mine - hs);
          hs += h;
          b -= h;
          sent += b;
          soff += b;
          stats_.bytes_sent += b;
        }
      }

      if (hr < sizeof theirs || done < total_recv) {
        const bool add = rstep < adding;
        iovec v[2];
        int k = 0;
        if (hr < sizeof theirs) v[k++] = {reinterpret_cast<char*>(&theirs) + hr, sizeof theirs - hr};
        char* dst = nullptr;
        if (rstep < steps) {
          const size_t s = seg_at(rstep + 1), left = seg_size(s) - roff;   // roff counts whole floats while adding
          dst = base + seg_begin(s) + roff;
          if (add) v[k++] = {scratch + carry, std::min(left, kScratch) - carry};
          else v[k++] = {dst, left};
        }
        msghdr m{};
        m.msg_iov = v;
        m.msg_iovlen = k;
        const ssize_t got = ::recvmsg(prev_.fd(), &m, 0);
        if (got == 0) lost(prev(), "while receiving");
        if (got < 0) {
          if (!detail::temporary(errno)) lost(prev(), "while receiving");
        } else {
          moved = true;
          size_t b = static_cast<size_t>(got);
          if (hr < sizeof theirs) {
            const size_t h = std::min(b, sizeof theirs - hr);
            hr += h;
            b -= h;
            if (hr == sizeof theirs) check(mine, theirs);
          }
          stats_.bytes_received += b;
          if (add) {
            const size_t have = carry + b, whole = have / 4 * 4;
            float* const d = reinterpret_cast<float*>(dst);
            const float* const src = scratch_.get();
            for (size_t i = 0; i < whole / 4; ++i) d[i] = src[i] + d[i];
            carry = have - whole;
            if (carry) std::memmove(scratch, scratch + whole, carry);
            b = whole;
          }
          done += b;
          roff += b;
        }
      }

      if (moved) {
        skip_empty();
        deadline = Clock::now() + timeout_;
        continue;
      }
      if (Clock::now() - (deadline - timeout_) < kSpin) continue;   // keep trying for a moment: waking up is slow
      // Nothing can move. The next rank never writes to us, so its connection turning readable means it closed, and that
      // matters only while we still owe it bytes (it may finish first and close properly).
      const bool want_recv = hr < sizeof theirs || done < total_recv;
      const bool owe = hs < sizeof mine || sent < total_send;
      const bool can_send = hs < sizeof mine || std::min(total_send, first + done) > sent;
      pollfd p[2] = {{want_recv ? prev_.fd() : -1, POLLIN, 0},
                     {owe ? next_.fd() : -1, static_cast<short>(can_send ? POLLIN | POLLOUT : POLLIN), 0}};
      const auto t0 = Clock::now();
      const bool ok = wait(p, 2, deadline);
      stats_.blocked_ns += ns(Clock::now() - t0);
      if (!ok)
        throw RingTimeout(me() + "no progress for " + std::to_string(seconds()) + " s in all_reduce, waiting for " +
                          (want_recv ? "rank " + std::to_string(prev()) + " to send"
                                     : "rank " + std::to_string(next()) + " to receive"));
      if (p[1].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
        char c;
        const ssize_t got = ::recv(next_.fd(), &c, 1, 0);
        if (got >= 0 || !detail::temporary(errno)) lost(next(), "while sending");
      }
    }
  }

  void check(const Header& mine, const Header& theirs) const {
    if (theirs.magic != kMagic || theirs.seq != mine.seq)
      throw RingError(me() + "out of step with rank " + std::to_string(prev()) + " (operation " +
                      std::to_string(mine.seq) + " against " + std::to_string(theirs.seq) + ")");
    if (theirs.bytes != mine.bytes)
      throw RingError(me() + "buffer sizes differ: " + std::to_string(mine.bytes) + " bytes here, " +
                      std::to_string(theirs.bytes) + " on rank " + std::to_string(prev()));
  }

  // ---- setup ---------------------------------------------------------------------------------------------------------
  // Each rank opens its own listening socket on a free port and tells rank 0 the number. When all have, rank 0 sends
  // everyone the list and a random job number. Then each rank connects to the next one. So one agreed port is enough.

  // Read exactly n bytes. False if the peer closed.
  bool read_all(int fd, void* out, size_t n, Clock::time_point deadline, const char* what) const {
    char* p = static_cast<char*>(out);
    while (n > 0) {
      const ssize_t got = ::recv(fd, p, n, 0);
      if (got > 0) { p += got; n -= static_cast<size_t>(got); continue; }
      if (got == 0 || !detail::temporary(errno)) return false;
      pollfd q{fd, POLLIN, 0};
      if (!wait(&q, 1, deadline)) throw RingTimeout(me() + "setup timed out after " + std::to_string(seconds()) + " s " + what);
    }
    return true;
  }
  bool write_all(int fd, const void* in, size_t n, Clock::time_point deadline) const {
    const char* p = static_cast<const char*>(in);
    while (n > 0) {
      const ssize_t put = ::send(fd, p, n, detail::kSendFlags);
      if (put > 0) { p += put; n -= static_cast<size_t>(put); continue; }
      if (put < 0 && !detail::temporary(errno)) return false;
      pollfd q{fd, POLLOUT, 0};
      if (!wait(&q, 1, deadline)) return false;
    }
    return true;
  }

  // Connect to a rank. Rank 0 may not be up yet, so keep trying (`retry`). The others were listening before their port was
  // given out, so a refusal means they are gone.
  Socket dial(uint16_t port, Clock::time_point deadline, int peer, bool retry) const {
    for (int pause = 2;; pause = std::min(pause * 2, 50)) {
      Socket s(::socket(AF_INET, SOCK_STREAM, 0));
      if (!s) throw RingError(me() + detail::sys_error("socket"));
      detail::prepare(s.fd());
      sockaddr_in a = detail::localhost(port);
      int err = 0;
      if (::connect(s.fd(), reinterpret_cast<sockaddr*>(&a), sizeof a) < 0) err = errno;
      if (err == EINPROGRESS || err == EINTR) {
        pollfd q{s.fd(), POLLOUT, 0};
        socklen_t len = sizeof err;
        err = ETIMEDOUT;
        if (wait(&q, 1, deadline)) ::getsockopt(s.fd(), SOL_SOCKET, SO_ERROR, &err, &len);
      }
      // A free port in the ephemeral range can be picked as our own source port, and then the socket connects to itself.
      if (err == 0 && detail::port_of(s.fd()) != port) return s;
      if (!retry && err != ETIMEDOUT) lost(peer, "during setup");
      if (Clock::now() >= deadline)
        throw RingTimeout(me() + "setup timed out after " + std::to_string(seconds()) + " s: nothing answers for rank " +
                          std::to_string(peer) + " on 127.0.0.1:" + std::to_string(port));
      s.reset();
      pollfd none{-1, 0, 0};
      wait(&none, 1, std::min(deadline, Clock::now() + std::chrono::milliseconds(pause)));
    }
  }

  Socket accept_one(const Socket& listener) const {   // empty if nobody is waiting
    Socket s(::accept(listener.fd(), nullptr, nullptr));
    if (s) detail::prepare(s.fd());
    else if (!detail::temporary(errno) && errno != ECONNABORTED) throw RingError(me() + detail::sys_error("accept"));
    return s;
  }

  void connect_ring(uint16_t port, Socket given) {
    const auto deadline = Clock::now() + timeout_;
    Socket mine = detail::listen_on(0);
    std::vector<uint32_t> ports(static_cast<size_t>(world_));
    ports[static_cast<size_t>(rank_)] = detail::port_of(mine.fd());
    uint64_t job = 0;

    if (rank_ == 0) {
      if (given) detail::prepare(given.fd());
      else given = detail::listen_on(port);
      gather(given, ports, job, deadline);
    } else {
      given.reset();
      Socket root = dial(port, deadline, 0, true);
      const Hello h{kMagic, static_cast<uint32_t>(world_), static_cast<uint32_t>(rank_), ports[static_cast<size_t>(rank_)]};
      Welcome w{};
      // A second more than rank 0 waits, so that when a rank is missing, rank 0 gets to say so.
      const auto patience = deadline + std::chrono::seconds(1);
      if (!write_all(root.fd(), &h, sizeof h, deadline) ||
          !read_all(root.fd(), &w, sizeof w, patience, "waiting for the other ranks to start") || w.magic != kMagic)
        lost(0, "during setup");
      if (w.status == kMissing) throw RingTimeout(me() + "setup failed: rank 0 says some ranks never connected");
      if (w.status == kMismatch) throw RingError(me() + "setup failed: rank 0 says ranks or world sizes do not agree");
      if (!read_all(root.fd(), ports.data(), 4 * ports.size(), deadline, "reading the port list")) lost(0, "during setup");
      job = w.job;
    }

    next_ = dial(static_cast<uint16_t>(ports[static_cast<size_t>(next())]), deadline, next(), false);
    const Link hello{kMagic, static_cast<uint32_t>(rank_), job};
    if (!write_all(next_.fd(), &hello, sizeof hello, deadline)) lost(next(), "during setup");
    while (!prev_) {
      pollfd q[2] = {{mine.fd(), POLLIN, 0}, {next_.fd(), POLLIN, 0}};   // the next rank never writes: readable is closed
      if (!wait(q, 2, deadline))
        throw RingTimeout(me() + "setup timed out after " + std::to_string(seconds()) + " s: rank " +
                          std::to_string(prev()) + " never connected");
      if (q[1].revents) lost(next(), "during setup");
      Socket s = accept_one(mine);
      Link l{};
      if (s && read_all(s.fd(), &l, sizeof l, deadline, "reading a greeting") && l.magic == kMagic && l.job == job &&
          l.rank == static_cast<uint32_t>(prev()))
        prev_ = std::move(s);
    }
  }

  // Rank 0: collect a Hello from everybody, then answer all of them. Strangers that connect are dropped.
  void gather(const Socket& listener, std::vector<uint32_t>& ports, uint64_t& job, Clock::time_point deadline) {
    struct Guest { Socket s; Hello h{}; size_t got = 0; };
    std::vector<Guest> guests;
    std::vector<Socket> ranks(static_cast<size_t>(world_));
    auto answer = [&](Status status) {
      const Welcome w{kMagic, status, job};
      for (size_t r = 1; r < ranks.size(); ++r) {
        if (!ranks[r]) continue;
        const bool ok = write_all(ranks[r].fd(), &w, sizeof w, deadline) &&
                        (status != kOk || write_all(ranks[r].fd(), ports.data(), 4 * ports.size(), deadline));
        if (!ok && status == kOk) lost(static_cast<int>(r), "during setup");
      }
    };
    for (int missing = world_ - 1; missing > 0;) {
      std::vector<pollfd> p{{listener.fd(), POLLIN, 0}};
      for (auto& g : guests) p.push_back({g.s.fd(), POLLIN, 0});
      const size_t n_guests = guests.size();
      for (auto& s : ranks) p.push_back({s.fd(), POLLIN, 0});   // readable before we answered: it closed
      if (!wait(p.data(), static_cast<nfds_t>(p.size()), deadline)) {
        std::string who;
        for (size_t r = 1; r < ranks.size(); ++r)
          if (!ranks[r]) who += (who.empty() ? "" : ", ") + std::to_string(r);
        answer(kMissing);
        throw RingTimeout(me() + "setup timed out after " + std::to_string(seconds()) + " s: never heard from rank " + who);
      }
      for (size_t r = 1; r < ranks.size(); ++r)
        if (p[1 + n_guests + r].revents) lost(static_cast<int>(r), "during setup");
      for (size_t i = 0; i < n_guests; ++i) {
        Guest& g = guests[i];
        if (!p[1 + i].revents) continue;
        const ssize_t got = ::recv(g.s.fd(), reinterpret_cast<char*>(&g.h) + g.got, sizeof g.h - g.got, 0);
        if (got < 0 && detail::temporary(errno)) continue;
        if (got <= 0) { g.s.reset(); continue; }
        g.got += static_cast<size_t>(got);
        if (g.got < sizeof g.h) continue;
        if (g.h.magic != kMagic) { g.s.reset(); continue; }
        const size_t r = g.h.rank;
        if (g.h.world != static_cast<uint32_t>(world_) || r == 0 || r >= ranks.size() || ranks[r]) {
          *std::find_if(ranks.begin() + 1, ranks.end(), [](const Socket& s) { return !s; }) = std::move(g.s);   // tell it too
          answer(kMismatch);
          throw RingError(me() + "a process joined as rank " + std::to_string(r) + " of " + std::to_string(g.h.world) +
                          ", expected distinct ranks 1 to " + std::to_string(world_ - 1) + " of " + std::to_string(world_));
        }
        ports[r] = g.h.port;
        ranks[r] = std::move(g.s);
        --missing;
      }
      std::erase_if(guests, [](const Guest& g) { return !g.s; });
      if (p[0].revents)
        if (Socket s = accept_one(listener)) guests.push_back({std::move(s), {}, 0});
    }
    std::random_device rd;
    job = (static_cast<uint64_t>(rd()) << 32) | rd();
    answer(kOk);
  }

  int rank_, world_;
  Idle idle_;
  Clock::duration timeout_{};
  Socket next_, prev_;
  std::unique_ptr<float[]> scratch_;
  uint32_t seq_ = 0;
  std::string state_;   // empty while usable
  Stats stats_;
};

}  // namespace exrl
