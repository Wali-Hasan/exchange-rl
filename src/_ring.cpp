// Python module exrl._ring: the ring all-reduce. Used through exrl.ring.RingReducer.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "exrl/ring.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using exrl::Ring;

NB_MODULE(_ring, m) {
  auto error = nb::exception<exrl::RingError>(m, "RingError", PyExc_RuntimeError);
  nb::exception<exrl::RingPeerLost>(m, "RingPeerLost", error.ptr());
  nb::exception<exrl::RingTimeout>(m, "RingTimeout", error.ptr());

  // The GIL is released while waiting. Every 100 ms of waiting it is taken for a moment so that Ctrl-C works.
  auto check_signals = [] {
    nb::gil_scoped_acquire gil;
    if (PyErr_CheckSignals() != 0) throw nb::python_error();
  };

  nb::class_<Ring>(m, "Ring")
      .def("__init__",
           [check_signals](Ring* self, int rank, int world, int port, double timeout, int listen_fd) {
             nb::gil_scoped_release nogil;
             new (self) Ring(rank, world, port, timeout, listen_fd, check_signals);
           },
           "rank"_a, "world"_a, "port"_a, "timeout"_a = 60.0, "listen_fd"_a = -1)
      // noconvert: a converted copy would be summed and thrown away.
      .def("all_reduce",
           [](Ring& self, nb::ndarray<float, nb::c_contig, nb::device::cpu> x) {
             float* const p = x.data();
             const size_t n = x.size();
             nb::gil_scoped_release nogil;
             self.all_reduce(p, n);
           },
           nb::arg("x").noconvert())
      .def("barrier", &Ring::barrier, nb::call_guard<nb::gil_scoped_release>())
      .def("close", &Ring::close)
      .def_prop_ro("rank", &Ring::rank)
      .def_prop_ro("world", &Ring::world)
      .def("stats", [](const Ring& self) {
        const auto& s = self.stats();
        nb::dict d;
        d["ops"] = s.ops;
        d["bytes_sent"] = s.bytes_sent;
        d["bytes_received"] = s.bytes_received;
        d["total_ns"] = s.total_ns;
        d["blocked_ns"] = s.blocked_ns;
        return d;
      });
}
