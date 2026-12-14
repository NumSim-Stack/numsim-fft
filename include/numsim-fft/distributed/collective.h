#ifndef NUMSIM_FFT_DISTRIBUTED_COLLECTIVE_H
#define NUMSIM_FFT_DISTRIBUTED_COLLECTIVE_H

#include "../core/error.h"
#include "../core/expected.h"

#include <mpl/mpl.hpp>

#include <cstddef>

namespace numsim::fft::detail {

/// Collective: true on every rank iff `value` is equal on all ranks.
inline bool same_on_all_ranks(mpl::communicator const &comm, std::size_t value) {
  unsigned long long lo{value}, hi{value};
  comm.allreduce(mpl::min<unsigned long long>(), lo);
  comm.allreduce(mpl::max<unsigned long long>(), hi);
  return lo == hi;
}

/// Collective: an error on any rank is returned on every rank (the largest code if several).
inline expected<void, error> agree_on(mpl::communicator const &comm, expected<void, error> const &local) {
  int code{local ? 0 : static_cast<int>(local.error()) + 1};
  comm.allreduce(mpl::max<int>(), code);
  if (code == 0)
    return {};
  return unexpected(static_cast<error>(code - 1));
}

} // namespace numsim::fft::detail

#endif // NUMSIM_FFT_DISTRIBUTED_COLLECTIVE_H
