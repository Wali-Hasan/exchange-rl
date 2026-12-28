// Ring all-reduce with one thread per rank: sums, equal bits, big buffers, errors. Runs under the sanitizers.
#include "exrl/ring.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <thread>

using namespace exrl;
using namespace std::chrono_literals;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

struct Port {   // a listening socket on a free port, handed to rank 0
  detail::Socket s = detail::listen_on(0);
  int port = detail::port_of(s.fd());
  int take() { const int fd = ::dup(s.fd()); s.reset(); return fd; }
};

template <class F> std::vector<std::exception_ptr> on_ranks(int world, F f) {
  std::vector<std::exception_ptr> errors(static_cast<size_t>(world));
  std::vector<std::thread> t;
  for (int r = 0; r < world; ++r)
    t.emplace_back([&, r] { try { f(r); } catch (...) { errors[static_cast<size_t>(r)] = std::current_exception(); } });
  for (auto& x : t) x.join();
  return errors;
}
void no_errors(const std::vector<std::exception_ptr>& e) { for (auto& p : e) if (p) std::rethrow_exception(p); }
template <class E> bool is(const std::exception_ptr& p) {
  if (!p) return false;
  try { std::rethrow_exception(p); } catch (const E&) { return true; } catch (...) { return false; }
}

float value(int rank, size_t i) {   // different sizes and signs, exact sums of small integers in one half
  const uint32_t h = static_cast<uint32_t>(i * 2654435761u) ^ static_cast<uint32_t>(rank * 40503u);
  return i % 2 ? static_cast<float>(h % 1000) : std::ldexp(static_cast<float>(h % 2001) - 1000.f, static_cast<int>(h >> 28) - 8);
}

void sums(int world, const std::vector<size_t>& lengths) {
  Port p;
  const int port = p.port, fd = p.take();
  std::vector<std::vector<float>> out(static_cast<size_t>(world));
  std::vector<std::unique_ptr<Ring>> rings(static_cast<size_t>(world));
  no_errors(on_ranks(world, [&](int r) {
    rings[static_cast<size_t>(r)] = std::make_unique<Ring>(r, world, port, 20, r == 0 ? fd : -1);
  }));
  for (size_t n : lengths) {
    no_errors(on_ranks(world, [&](int r) {
      auto& x = out[static_cast<size_t>(r)];
      x.assign(n + 2, 7.f);   // guard value on both sides
      for (size_t i = 0; i < n; ++i) x[i + 1] = value(r, i);
      rings[static_cast<size_t>(r)]->all_reduce(x.data() + 1, n);
    }));
    for (auto& x : out) {
      CHECK(std::memcmp(x.data(), out[0].data(), 4 * x.size()) == 0);
      CHECK(x.front() == 7.f && x.back() == 7.f);
    }
    for (size_t i = 0; i < n; ++i) {
      double want = 0, size = 0;
      for (int r = 0; r < world; ++r) { want += value(r, i); size += std::fabs(value(r, i)); }
      CHECK(std::fabs(out[0][i + 1] - want) <= 1.2e-7 * world * size);
    }
  }
}

int main() {
  sums(1, {0, 1, 5});
  for (int w = 2; w <= 6; ++w) {
    std::vector<size_t> lengths;
    for (size_t n = 0; n <= 20; ++n) lengths.push_back(n);
    for (size_t n : {1000u, 65535u, 65536u, 65537u, 300001u}) lengths.push_back(n);
    for (int i = 0; i < 200; ++i) lengths.push_back(static_cast<size_t>(i * 37 % 501));
    sums(w, lengths);
  }
  sums(2, {6'000'001});   // 24 MB: far more than the socket buffers
  sums(3, {6'000'001});

  {   // ranks start in any order, rank 0 last, and find the port without a ready listener
    Port p;
    const int port = p.port;
    p.s.reset();
    no_errors(on_ranks(4, [&](int r) {
      std::this_thread::sleep_for(60ms * (3 - r));
      Ring ring(r, 4, port, 20);
      float x = static_cast<float>(r);
      ring.all_reduce(&x, 1);
      CHECK(x == 6.f);
    }));
  }
  {   // one rank leaves: the others fail at once and stay failed
    Port p;
    const int port = p.port, fd = p.take();
    const auto t0 = std::chrono::steady_clock::now();
    auto e = on_ranks(4, [&](int r) {
      Ring ring(r, 4, port, 30, r == 0 ? fd : -1);
      ring.barrier();
      if (r == 2) return;
      std::vector<float> x(1'000'000, 1.f);
      try { ring.all_reduce(x.data(), x.size()); } catch (const RingPeerLost&) {
        try { ring.barrier(); } catch (const RingError& again) { CHECK(std::string(again.what()).find("broken") != std::string::npos); }
        throw;
      }
    });
    CHECK(std::chrono::steady_clock::now() - t0 < 5s);
    for (int r = 0; r < 4; ++r) CHECK(is<RingPeerLost>(e[static_cast<size_t>(r)]) == (r != 2));
  }
  {   // one rank stops taking part but keeps its connections: a timeout
    Port p;
    const int port = p.port, fd = p.take();
    auto e = on_ranks(3, [&](int r) {
      Ring ring(r, 3, port, r == 1 ? 20 : 0.5, r == 0 ? fd : -1);
      if (r == 1) { std::this_thread::sleep_for(1200ms); return; }
      ring.barrier();
    });
    CHECK(is<RingTimeout>(e[0]) || is<RingTimeout>(e[2]));
    CHECK(is<RingError>(e[0]) && is<RingError>(e[2]) && !e[1]);
  }
  {   // different lengths are an error, not a hang
    Port p;
    const int port = p.port, fd = p.take();
    auto e = on_ranks(3, [&](int r) {
      Ring ring(r, 3, port, 20, r == 0 ? fd : -1);
      std::vector<float> x(r == 1 ? 11 : 10);
      ring.all_reduce(x.data(), x.size());
    });
    for (auto& p2 : e) CHECK(is<RingError>(p2));
  }
  {   // a rank that never starts, and two processes that claim the same rank
    Port p, q;
    const int port = p.port, fd = p.take();
    auto e = on_ranks(3, [&](int r) { if (r != 2) Ring ring(r, 3, port, 0.5, r == 0 ? fd : -1); });
    CHECK(is<RingTimeout>(e[0]) && is<RingError>(e[1]));
    const int port2 = q.port, fd2 = q.take();
    e = on_ranks(3, [&](int r) { Ring ring(r == 2 ? 1 : r, 3, port2, 10, r == 0 ? fd2 : -1); });
    for (auto& p2 : e) CHECK(is<RingError>(p2) && !is<RingTimeout>(p2));
  }
  {   // strangers on the port are ignored
    Port p;
    const int port = p.port, fd = p.take();
    auto call = [&](const char* text) {
      detail::Socket s(::socket(AF_INET, SOCK_STREAM, 0));
      sockaddr_in a = detail::localhost(static_cast<uint16_t>(port));
      CHECK(::connect(s.fd(), reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
      if (*text) CHECK(::send(s.fd(), text, std::strlen(text), 0) > 0);
      return s;
    };
    auto silent = call(""), http = call("GET / HTTP/1.1\r\n\r\n");
    no_errors(on_ranks(2, [&](int r) { Ring ring(r, 2, port, 10, r == 0 ? fd : -1); ring.barrier(); }));
  }
  std::puts("ok");
}
