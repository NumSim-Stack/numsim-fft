#ifndef NUMSIM_FFT_DISTRIBUTED_DISTRIBUTED_PLAN_H
#define NUMSIM_FFT_DISTRIBUTED_DISTRIBUTED_PLAN_H

#if !defined(NUMSIM_FFT_HAS_MPI)
#error "numsim-fft: distributed plans need NUMSIM_FFT_ENABLE_MPI"
#endif

#include "collective.h"
#include "../core/error.h"
#include "../core/expected.h"
#include "../transform/plan.h"
#include "pipelined_exchange.h"
#include "slab_decomposition.h"
#include "transpose.h"

#include <mpl/mpl.hpp>

#include <algorithm>
#include <array>
#include <utility>
#include <vector>
#include <cstddef>

namespace numsim::fft {

/**
 * @brief n-D transform (Dim >= 2) of a field distributed over the ranks of
 * an MPI communicator, with a slab decomposition.
 *
 * Layouts (each rank holds an ordinary field with local extents):
 *  - physical space: split along axis 0,
 *    local extents [n0_local, N1, ..., N_{d-1}], starting at physical_offset();
 *  - spectral space: split along axis 1, kept in natural axis order,
 *    local extents [S0, s1_local, S2, ...] of the global spectral grid S,
 *    starting at spectral_offset() on axis 1.
 *
 * Forward: transforms along axes 1..d-1 locally, one global transpose
 * (MPI_Alltoallv), then the axis-0 transform. Backward mirrors it. The
 * kinds, domains and normalisation are those of plan (the global logical
 * size is used for normalisation). If the half-spectrum axis of an r2c plan
 * is axis 0, the local phase stays real and the r2c runs after the transpose.
 *
 * The local passes take any executor, so MPI combines with OpenMP or HPX
 * within a rank. Ranks may own no rows or columns (more ranks than points).
 *
 * Collective semantics: create(), forward(), backward() and the destructor
 * are collective over the communicator (the plan duplicates it). Errors are
 * agreed on by all ranks: if any rank's fields do not match, every rank
 * returns error::extents_mismatch and nobody enters the transpose. The plan
 * is move-only, so no rank can duplicate the communicator on its own.
 *
 * Pass a workspace in loops: the pre/post-transpose fields, the MPI pack
 * buffers and the MPI layouts then persist between calls.
 *
 * plan_options::exchange_chunks > 1 pipelines the exchange (no hooks; identical results).
 */
template <real_scalar T, std::size_t Dim> class distributed_plan {
  static_assert(Dim >= 2, "distributed_plan: slab decomposition needs Dim >= 2");

public:
  using size_type = std::size_t;
  using kinds_type = std::array<axis_kind, Dim>;
  using extents_type = extents<Dim>;

  [[nodiscard]] static expected<distributed_plan, error>
  create(mpl::communicator const &comm, extents_type const &global, transform_domain domain,
         kinds_type const &kinds, plan_options const &options = {}) {
    // Validates the arguments exactly as a serial plan would.
    auto serial{plan<T, Dim>::create(global, domain, kinds, options)};
    if (!serial)
      return unexpected(serial.error());
    if (!detail::same_on_all_ranks(comm, options.exchange_chunks))
      return unexpected(error::options_mismatch);
    return distributed_plan{comm, *serial, domain, kinds, options};
  }

  extents_type const &global_physical_extents() const noexcept { return _global_physical; }
  extents_type const &global_spectral_extents() const noexcept { return _global_spectral; }
  extents_type const &local_physical_extents() const noexcept { return _local_physical; }
  extents_type const &local_spectral_extents() const noexcept { return _local_spectral; }

  /// First global index along axis 0 of the local physical slab.
  size_type physical_offset() const noexcept { return _rows.offset(_rank); }

  /// First global index along axis 1 of the local spectral slab.
  size_type spectral_offset() const noexcept { return _cols.offset(_rank); }

  mpl::communicator const &communicator() const noexcept { return _comm; }

  distributed_plan(distributed_plan const &) = delete;
  distributed_plan &operator=(distributed_plan const &) = delete;
  distributed_plan(distributed_plan &&) noexcept = default;
  distributed_plan &operator=(distributed_plan &&) noexcept = default;

  template <typename EIn, typename AIn, typename EOut, typename AOut,
            executor Exec = sequential_executor>
  [[nodiscard]] expected<void, error> forward(field<EIn, Dim, AIn> const &in,
                                              field<EOut, Dim, AOut> &out,
                                              Exec const &exec = {}) const {
    workspace<T> ws;
    return forward(in, out, exec, ws);
  }
  template <typename EIn, typename AIn, typename EOut, typename AOut>
  [[nodiscard]] expected<void, error> forward(field<EIn, Dim, AIn> const &in,
                                              field<EOut, Dim, AOut> &out, workspace<T> &ws) const {
    return forward(in, out, sequential_executor{}, ws);
  }
  template <typename EIn, typename AIn, typename EOut, typename AOut, executor Exec>
  [[nodiscard]] expected<void, error> forward(field<EIn, Dim, AIn> const &in,
                                              field<EOut, Dim, AOut> &out, Exec const &exec,
                                              workspace<T> &ws) const {
    return forward_impl(in, out, exec, ws, static_cast<no_hook const *>(nullptr));
  }
  /// With a load hook on the first (local) pass; points are local indices.
  template <typename EIn, typename AIn, typename EOut, typename AOut, executor Exec, typename F>
  [[nodiscard]] expected<void, error> forward(field<EIn, Dim, AIn> const &in,
                                              field<EOut, Dim, AOut> &out, Exec const &exec,
                                              workspace<T> &ws, load_hook<F> const &hook) const {
    return forward_impl(in, out, exec, ws, &hook.f);
  }

private:
  template <typename EIn, typename AIn, typename EOut, typename AOut, typename Exec, typename Load>
  expected<void, error> forward_impl(field<EIn, Dim, AIn> const &in, field<EOut, Dim, AOut> &out,
                                     Exec const &exec, workspace<T> &ws, Load const *load) const {
    if (!all_ranks_match(in.extents() == _local_physical && out.extents() == _local_spectral))
      return unexpected(error::extents_mismatch);
    constexpr size_type C{field<EIn, Dim, AIn>::components};
    T const s{_scale_forward};
    if (_chunks > 1 && load == nullptr) {
      if (_half_spectrum_on_axis0) {
        auto &a{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
        auto &b{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_b, _axis0.physical_extents())};
        return forward_overlapped<C>(in, a, b, exec, ws).and_then([&] {
          return _axis0.template run<true>(b, out, exec, s, ws);
        });
      }
      auto &a{temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
      return forward_overlapped<C>(in, a, out, exec, ws).and_then([&] {
        return _axis0.template run<true>(out, out, exec, s, ws);
      });
    }
    if (_half_spectrum_on_axis0) {
      // real local phase, real transpose, then r2c along axis 0
      auto &a{
          temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
      auto &b{
          temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_b, _axis0.physical_extents())};
      return _local
          .template run<true>(in, a, exec, T(1), ws, nullptr, load, static_cast<no_hook *>(nullptr))
          .and_then([&] { return transpose<true, C>(a, b, ws); })
          .and_then([&] { return _axis0.template run<true>(b, out, exec, s, ws); });
    }
    auto &a{
        temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
    return _local
        .template run<true>(in, a, exec, T(1), ws, nullptr, load, static_cast<no_hook *>(nullptr))
        .and_then([&] { return transpose<true, C>(a, out, ws); })
        .and_then([&] { return _axis0.template run<true>(out, out, exec, s, ws); });
  }

public:
  template <typename EIn, typename AIn, typename EOut, typename AOut,
            executor Exec = sequential_executor>
  [[nodiscard]] expected<void, error> backward(field<EIn, Dim, AIn> const &in,
                                               field<EOut, Dim, AOut> &out,
                                               Exec const &exec = {}) const {
    workspace<T> ws;
    return backward(in, out, exec, ws);
  }
  template <typename EIn, typename AIn, typename EOut, typename AOut>
  [[nodiscard]] expected<void, error>
  backward(field<EIn, Dim, AIn> const &in, field<EOut, Dim, AOut> &out, workspace<T> &ws) const {
    return backward(in, out, sequential_executor{}, ws);
  }
  template <typename EIn, typename AIn, typename EOut, typename AOut, executor Exec>
  [[nodiscard]] expected<void, error> backward(field<EIn, Dim, AIn> const &in,
                                               field<EOut, Dim, AOut> &out, Exec const &exec,
                                               workspace<T> &ws) const {
    return backward_impl(in, out, exec, ws, static_cast<no_hook *>(nullptr));
  }
  /// With a store hook on the last (local) pass; points are local indices.
  template <typename EIn, typename AIn, typename EOut, typename AOut, executor Exec, typename S>
  [[nodiscard]] expected<void, error> backward(field<EIn, Dim, AIn> const &in,
                                               field<EOut, Dim, AOut> &out, Exec const &exec,
                                               workspace<T> &ws, store_hook<S> hook) const {
    return backward_impl(in, out, exec, ws, &hook.s);
  }

private:
  template <typename EIn, typename AIn, typename EOut, typename AOut, typename Exec, typename Store>
  expected<void, error> backward_impl(field<EIn, Dim, AIn> const &in, field<EOut, Dim, AOut> &out,
                                      Exec const &exec, workspace<T> &ws, Store *store) const {
    if (!all_ranks_match(in.extents() == _local_spectral && out.extents() == _local_physical))
      return unexpected(error::extents_mismatch);
    constexpr size_type C{field<EIn, Dim, AIn>::components};
    T const s{_scale_backward};
    if (_chunks > 1 && store == nullptr) {
      if (_half_spectrum_on_axis0) {
        auto &b{temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_b, _axis0.physical_extents())};
        auto &a{temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
        return _axis0.template run<false>(in, b, exec, T(1), ws).and_then([&] {
          return backward_overlapped<C>(b, a, out, exec, s, ws);
        });
      }
      auto &b{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_b, _axis0.spectral_extents())};
      auto &a{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
      return _axis0.template run<false>(in, b, exec, T(1), ws).and_then([&] {
        return backward_overlapped<C>(b, a, out, exec, s, ws);
      });
    }
    if (_half_spectrum_on_axis0) {
      auto &b{
          temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_b, _axis0.physical_extents())};
      auto &a{
          temporary<field<EOut, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
      return _axis0.template run<false>(in, b, exec, T(1), ws)
          .and_then([&] { return transpose<false, C>(b, a, ws); })
          .and_then([&] {
            return _local.template run<false>(a, out, exec, s, ws, nullptr,
                                              static_cast<no_hook const *>(nullptr), store);
          });
    }
    auto &b{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_b, _axis0.spectral_extents())};
    auto &a{temporary<field<EIn, Dim>>(ws, workspace_slot::transpose_a, _local.spectral_extents())};
    return _axis0.template run<false>(in, b, exec, T(1), ws)
        .and_then([&] { return transpose<false, C>(b, a, ws); })
        .and_then([&] {
          return _local.template run<false>(a, out, exec, s, ws, nullptr,
                                            static_cast<no_hook const *>(nullptr), store);
        });
  }

  /// Local passes on chunks of rows pipelined with the rows -> cols
  /// exchange (pre: the local transform's output, dst: the transposed field).
  template <size_type C, typename EIn, typename AIn, typename Epre, typename Edst, typename Adst, typename Exec>
  expected<void, error> forward_overlapped(field<EIn, Dim, AIn> const &in, field<Epre, Dim> &pre,
                                           field<Edst, Dim, Adst> &dst, Exec const &exec, workspace<T> &ws) const {
    using S = typename field<Epre, Dim>::scalar_type;
    if (!exchange_fits_int(C))
      return unexpected(error::message_too_large);
    size_type const rows{_local_physical[0]}, in_row{_local_physical.inner(0) * C},
        pre_row{_local.spectral_extents().inner(0) * C};
    expected<void, error> status{};
    exchange<S>(C).a_to_b(
        pre.data(), dst.data(), ws,
        [&](size_type j) {
          auto const [r0, r1]{detail::pipelined_exchange<S>::chunk(j, rows, _chunks)};
          if (r1 > r0 && status)
            status = local_chunk(r1 - r0).template run_ptr<true, C>(in.data() + r0 * in_row,
                                                                      pre.data() + r0 * pre_row, exec, T(1), ws);
        },
        [](size_type) {});
    return detail::agree_on(_comm, status); // ranks without rows ran no pass
  }

  /// cols -> rows exchange pipelined with the local backward passes.
  template <size_type C, typename Esrc, typename Epre, typename EOut, typename AOut, typename Exec>
  expected<void, error> backward_overlapped(field<Esrc, Dim> const &src, field<Epre, Dim> &pre,
                                            field<EOut, Dim, AOut> &out, Exec const &exec, T s,
                                            workspace<T> &ws) const {
    using S = typename field<Epre, Dim>::scalar_type;
    if (!exchange_fits_int(C))
      return unexpected(error::message_too_large);
    size_type const rows{_local_physical[0]}, out_row{_local_physical.inner(0) * C},
        pre_row{_local.spectral_extents().inner(0) * C};
    expected<void, error> status{};
    exchange<S>(C).b_to_a(
        src.data(), pre.data(), ws, [](size_type) {},
        [&](size_type j) {
          auto const [r0, r1]{detail::pipelined_exchange<S>::chunk(j, rows, _chunks)};
          if (r1 > r0 && status)
            status = local_chunk(r1 - r0).template run_ptr<false, C>(pre.data() + r0 * pre_row,
                                                                       out.data() + r0 * out_row, exec, s, ws);
        });
    return detail::agree_on(_comm, status); // ranks without rows ran no pass
  }

  /// rows <-> cols as a pipelined exchange: a = physical axis 0 (rows),
  /// b = spectral axis 1 (cols), chunks of every rank's rows.
  template <typename S> detail::pipelined_exchange<S> exchange(size_type C) const {
    auto const &ref{_half_spectrum_on_axis0 ? _global_physical : _global_spectral};
    return {_comm, 1, _rows, _cols, ref.inner(1) * C, _chunks, detail::pipelined_exchange<S>::split::a,
            workspace_slot::exchange_cache};
  }

  bool exchange_fits_int(size_type C) const noexcept {
    auto const &ref{_half_spectrum_on_axis0 ? _global_physical : _global_spectral};
    return detail::transpose_fits_int(_rows, _cols, ref.inner(1) * C);
  }

  /// The local plan for a chunk of `rows` rows.
  plan<T, Dim> const &local_chunk(size_type rows) const {
    for (auto const &[n, p] : _local_chunks)
      if (n == rows)
        return p;
    return _local; // not reached: every chunk size has a plan
  }

  std::vector<std::pair<size_type, plan<T, Dim>>> make_local_chunks(transform_domain domain, kinds_type const &kinds,
                                                                     plan_options const &options) const {
    std::vector<std::pair<size_type, plan<T, Dim>>> chunks;
    if (_chunks < 2)
      return chunks;
    for (size_type j{0}; j < _chunks; ++j) {
      auto const [r0, r1]{detail::chunk_range(j, _local_physical[0], _chunks)};
      size_type const n{r1 - r0};
      if (n == 0 || std::ranges::any_of(chunks, [n](auto const &c) { return c.first == n; }))
        continue;
      chunks.emplace_back(n, make_local(domain, kinds, options, _local_physical.with_extent(0, n)));
    }
    return chunks;
  }

public:
private:
  distributed_plan(mpl::communicator const &comm, plan<T, Dim> const &global,
                   transform_domain domain, kinds_type const &kinds, plan_options const &options)
      : _comm{comm}, _rank{static_cast<size_type>(_comm.rank())},
        _size{static_cast<size_type>(_comm.size())}, _scale_forward{global.scale(true)},
        _scale_backward{global.scale(false)}, _global_physical{global.physical_extents()},
        _global_spectral{global.spectral_extents()}, _rows{_global_physical[0], _size},
        _cols{_global_spectral[1], _size},
        _half_spectrum_on_axis0{global.r2c_axis() == size_type{0}},
        _local_physical{_global_physical.with_extent(0, _rows.local_size(_rank))},
        _local_spectral{_global_spectral.with_extent(1, _cols.local_size(_rank))},
        _local{make_local(domain, kinds, options, _local_physical)}, _axis0{make_axis0(domain, kinds, options)},
        _chunks{std::max<size_type>(options.exchange_chunks, 1)},
        _local_chunks{make_local_chunks(domain, kinds, options)} {}

  /// Transforms along axes 1..d-1 on [rows, N1, ...].
  plan<T, Dim> make_local(transform_domain domain, kinds_type kinds, plan_options options,
                          extents_type const &shape) const {
    kinds[0] = axis_kind::identity;
    options.norm = normalization::none;
    if (_half_spectrum_on_axis0)
      domain = transform_domain::real_to_real; // axes 1.. are DCT/DST or identity
    return plan<T, Dim>::create(shape, domain, kinds, options).value();
  }

  /// Transform along axis 0 on the transposed layout [N0, m1_local, ...].
  plan<T, Dim> make_axis0(transform_domain domain, kinds_type const &all,
                          plan_options options) const {
    kinds_type kinds;
    kinds.fill(axis_kind::identity);
    kinds[0] = all[0];
    options.norm = normalization::none;
    if (_half_spectrum_on_axis0)
      return plan<T, Dim>::create(_global_physical.with_extent(1, _cols.local_size(_rank)),
                                  transform_domain::real_to_complex, kinds, options)
          .value();
    if (domain == transform_domain::real_to_complex)
      domain = transform_domain::complex_to_complex; // data are complex after r2c
    return plan<T, Dim>::create(_local_spectral, domain, kinds, options).value();
  }

  /// Field of the given extents kept in the workspace (rebuilt on change).
  template <typename F>
  static F &temporary(workspace<T> &ws, size_type slot, extents_type const &e) {
    return ws.template object<F>(
        slot, [&] { return F{e}; }, [&](F const &f) { return f.extents() == e; });
  }

  /// Collective agreement on a local condition (logical and over ranks).
  bool all_ranks_match(bool local) const {
    int ok{local ? 1 : 0};
    _comm.allreduce(mpl::min<int>(), ok);
    return ok == 1;
  }

  /// rows <-> cols redistribution of the first two axes.
  template <bool RowsToCols, size_type C, typename E1, typename A1, typename E2, typename A2>
  expected<void, error> transpose(field<E1, Dim, A1> const &src, field<E2, Dim, A2> &dst,
                                  workspace<T> &ws) const {
    using S = typename field<E1, Dim, A1>::scalar_type;
    // src/dst of the transpose share axes 2.. with the global spectral grid,
    // except in the axis-0 half-spectrum case (then the physical grid).
    auto const &ref{_half_spectrum_on_axis0 ? _global_physical : _global_spectral};
    detail::slab_transpose<S> const t{_comm, _rows, _cols, ref.inner(1) * C};
    if (!t.fits_int()) // same verdict on every rank
      return unexpected(error::message_too_large);
    if constexpr (RowsToCols)
      t.rows_to_cols(src.data(), dst.data(), ws);
    else
      t.cols_to_rows(src.data(), dst.data(), ws);
    return {};
  }

  mpl::communicator _comm;
  size_type _rank;
  size_type _size;
  T _scale_forward;
  T _scale_backward;
  extents_type _global_physical;
  extents_type _global_spectral;
  slab_decomposition _rows; // physical axis 0 (also axis 0 of the transpose)
  slab_decomposition _cols; // spectral axis 1
  bool _half_spectrum_on_axis0;
  extents_type _local_physical;
  extents_type _local_spectral;
  plan<T, Dim> _local;
  plan<T, Dim> _axis0;
  size_type _chunks;                                              // exchange_chunks
  std::vector<std::pair<size_type, plan<T, Dim>>> _local_chunks; // local plans per chunk row count
};

template <real_scalar T, std::size_t Dim>
[[nodiscard]] expected<distributed_plan<T, Dim>, error>
make_distributed_c2c_plan(mpl::communicator const &comm, extents<Dim> const &global,
                          std::array<axis_kind, Dim> const &kinds = {},
                          plan_options const &options = {}) {
  return distributed_plan<T, Dim>::create(comm, global, transform_domain::complex_to_complex, kinds,
                                          options);
}

template <real_scalar T, std::size_t Dim>
[[nodiscard]] expected<distributed_plan<T, Dim>, error>
make_distributed_r2c_plan(mpl::communicator const &comm, extents<Dim> const &global,
                          std::array<axis_kind, Dim> const &kinds = {},
                          plan_options const &options = {}) {
  return distributed_plan<T, Dim>::create(comm, global, transform_domain::real_to_complex, kinds,
                                          options);
}

template <real_scalar T, std::size_t Dim>
[[nodiscard]] expected<distributed_plan<T, Dim>, error>
make_distributed_r2r_plan(mpl::communicator const &comm, extents<Dim> const &global,
                          std::array<axis_kind, Dim> const &kinds,
                          plan_options const &options = {}) {
  return distributed_plan<T, Dim>::create(comm, global, transform_domain::real_to_real, kinds,
                                          options);
}

} // namespace numsim::fft

#endif // NUMSIM_FFT_DISTRIBUTED_DISTRIBUTED_PLAN_H
