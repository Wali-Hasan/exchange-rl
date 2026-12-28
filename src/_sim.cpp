// Python bindings for the simulator. python/exrl/sim.py is the interface to use.
#include <atomic>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include "exrl/book_env.hpp"
#include "exrl/naive_book.hpp"
#include "exrl/toy_env.hpp"
#include "exrl/vec_sim.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace exrl;

namespace {

using Actions = nb::ndarray<const std::int32_t, nb::shape<-1, 2>, nb::c_contig, nb::device::cpu>;

// The GIL is released while the simulator runs, so a second Python thread could call in. That is refused, not raced.
template <class Env>
struct PySim {
  VecSim<Env> sim;
  std::atomic_flag busy;

  PySim(std::int64_t n, int n_threads, std::uint64_t seed, std::uint64_t first_slot, const typename Env::Config& c)
      : sim(n, n_threads, seed, first_slot, c) {}

  template <class F>
  void locked(F&& f) {
    if (busy.test_and_set(std::memory_order_acquire)) throw std::runtime_error("this simulator is already running in another thread");
    struct Clear {
      std::atomic_flag& b;
      ~Clear() { b.clear(std::memory_order_release); }
    } clear{busy};
    f();
  }
};

template <class Env>
nb::class_<PySim<Env>> bind_sim(nb::module_& m, const char* name) {
  using S = PySim<Env>;
  return nb::class_<S>(m, name)
      .def(nb::init<std::int64_t, int, std::uint64_t, std::uint64_t, const typename Env::Config&>(), "n"_a, "n_threads"_a = 1,
           "seed"_a = 0, "first_slot"_a = 0, "config"_a = typename Env::Config{}, nb::call_guard<nb::gil_scoped_release>())
      .def("reset", [](S& s) { s.locked([&] { s.sim.reset(); }); }, nb::call_guard<nb::gil_scoped_release>())
      .def("step",
           [](S& s, Actions a) {
             if (a.shape(0) != s.sim.n()) throw std::invalid_argument("action must have shape [n, 2]");
             const std::int32_t* p = a.data();
             nb::gil_scoped_release release;
             s.locked([&] { s.sim.step(p); });
           },
           "action"_a.noconvert())
      // Views of memory the simulator owns. Each keeps the simulator alive.
      .def_prop_ro("obs", [](S& s) { return nb::ndarray<nb::numpy, float, nb::ndim<2>>(s.sim.obs(), {s.sim.n(), std::size_t{Env::kObsDim}}); },
                   nb::rv_policy::reference_internal)
      .def_prop_ro("reward", [](S& s) { return nb::ndarray<nb::numpy, float, nb::ndim<1>>(s.sim.reward(), {s.sim.n()}); },
                   nb::rv_policy::reference_internal)
      .def_prop_ro("done", [](S& s) { return nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<1>>(s.sim.done(), {s.sim.n()}); },
                   nb::rv_policy::reference_internal)
      .def_prop_ro("n", [](S& s) { return s.sim.n(); })
      .def_prop_ro("obs_dim", [](S&) { return Env::kObsDim; })
      .def_prop_ro("n_actions", [](S& s) { return s.sim.env().n_actions(); })
      .def_prop_ro("horizon", [](S& s) { return s.sim.env().horizon(); })
      .def_prop_ro("threads", [](S& s) { return s.sim.threads(); });
}

// What is inside one slot, hidden parts included. For tests, not for agents.
template <class BookT>
nb::dict book_state(PySim<BookEnv<BookT>>& s, std::size_t i) {
  if (i >= s.sim.n()) throw nb::index_error("no such slot");
  const auto& slot = s.sim.slot(i);
  nb::list bids, asks;
  if (slot.book.size() != 0) {
    for (Price p = slot.book.best_bid(); p >= 0; --p)
      if (const Qty q = slot.book.depth(Side::Buy, p)) bids.append(nb::make_tuple(p, q));
    for (Price p = slot.book.best_ask(); p <= BookEnv<BookT>::kMaxPrice; ++p)
      if (const Qty q = slot.book.depth(Side::Sell, p)) asks.append(nb::make_tuple(p, q));
  }
  nb::dict d;
  d["fair"] = static_cast<double>(slot.fair) / BookEnv<BookT>::kTick;
  d["cash"] = slot.cash;
  d["inventory"] = slot.inventory;
  d["t"] = slot.t;
  d["orders"] = slot.book.size();
  d["bids"] = bids;
  d["asks"] = asks;
  return d;
}

}  // namespace

NB_MODULE(_sim, m) {
  nb::class_<ToyConfig>(m, "ToyConfig")
      .def(nb::init<>())
      .def_rw("A", &ToyConfig::A)
      .def_rw("k", &ToyConfig::k)
      .def_rw("dt", &ToyConfig::dt)
      .def_rw("T", &ToyConfig::T)
      .def_rw("Q", &ToyConfig::Q)
      .def_rw("phi", &ToyConfig::phi)
      .def_rw("d", &ToyConfig::d)
      .def_rw("n_actions", &ToyConfig::n_actions);
  bind_sim<ToyEnv>(m, "ToySim");

  nb::class_<BookConfig>(m, "BookConfig")
      .def(nb::init<>())
      .def_rw("T", &BookConfig::T)
      .def_rw("n_actions", &BookConfig::n_actions)
      .def_rw("size", &BookConfig::size)
      .def_rw("cap", &BookConfig::cap)
      .def_rw("phi", &BookConfig::phi)
      .def_rw("limit_rate", &BookConfig::limit_rate)
      .def_rw("noise_rate", &BookConfig::noise_rate)
      .def_rw("informed_rate", &BookConfig::informed_rate)
      .def_rw("news_rate", &BookConfig::news_rate)
      .def_rw("cancel_rate", &BookConfig::cancel_rate)
      .def_rw("half_spread", &BookConfig::half_spread)
      .def_rw("depth_decay", &BookConfig::depth_decay)
      .def_rw("news_size", &BookConfig::news_size)
      .def_rw("limit_size", &BookConfig::limit_size)
      .def_rw("noise_size", &BookConfig::noise_size)
      .def_rw("informed_size", &BookConfig::informed_size);
  bind_sim<BookEnv<Book>>(m, "BookSim").def("state", &book_state<Book>, "slot"_a);
  bind_sim<BookEnv<NaiveBook>>(m, "NaiveBookSim").def("state", &book_state<NaiveBook>, "slot"_a);
}
