#ifndef NUMSIM_FFT_TESTS_REFERENCE_DFT_H
#define NUMSIM_FFT_TESTS_REFERENCE_DFT_H

// Naive O(N^2) reference transforms, evaluated in at least 106 bits (double-double, or
// long double where it is a quad type), so they are more precise than every precision the
// library is tested in; long double alone is only double on Apple ARM64 and with MSVC.
// They define the conventions the library has to match:
//  - periodic: X_k = sum_n x_n exp(sign * 2 pi i n k / N), forward sign = -1,
//    unnormalised in both directions (as FFTW).
//  - r2r: FFTW REDFT00/10/01/11 and RODFT00/10/01/11, unnormalised.

#include <numsim-fft/transform/axis_kind.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ref {

using real = long double;
using complex = std::complex<long double>;

inline constexpr real pi = std::numbers::pi_v<long double>;

namespace detail {

/// Double-double number hi + lo, about 106 bits. Sums and products are the error-free
/// transformations of Dekker and Knuth; two_prod needs a correctly rounded fma.
struct dd {
  double hi{0}, lo{0};
};

inline dd quick_two_sum(double a, double b) {
  double const s{a + b};
  return {s, b - (s - a)};
}
inline dd two_sum(double a, double b) {
  double const s{a + b};
  double const v{s - a};
  return {s, (a - (s - v)) + (b - v)};
}
inline dd two_prod(double a, double b) {
  double const p{a * b};
  return {p, std::fma(a, b, -p)};
}
// Dekker's addition: error below 2^-104 (|a| + |b|), ample for a reference and half the work
// of the cancellation-proof variant.
inline dd operator+(dd a, dd b) {
  dd s{two_sum(a.hi, b.hi)};
  s.lo += a.lo + b.lo;
  return quick_two_sum(s.hi, s.lo);
}
inline dd operator-(dd a) { return {-a.hi, -a.lo}; }
inline dd operator-(dd a, dd b) { return a + -b; }
inline dd operator*(dd a, dd b) {
  dd p{two_prod(a.hi, b.hi)};
  p.lo += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p.hi, p.lo);
}
inline dd operator/(dd a, double b) {
  double const q1{a.hi / b};
  dd const p{two_prod(q1, b)};
  dd s{two_sum(a.hi, -p.hi)};
  s.lo += a.lo - p.lo;
  return quick_two_sum(q1, (s.hi + s.lo) / b);
}
inline dd &operator+=(dd &a, dd b) { return a = a + b; }

/// The accumulation type: long double where it has at least 106 bits, else double-double.
using acc = std::conditional_t<(std::numeric_limits<long double>::digits >= 106), long double, dd>;

template <typename A = acc> A to_acc(long double x) {
  if constexpr (std::is_same_v<A, long double>) {
    return x;
  } else {
    double const hi{static_cast<double>(x)};
    return {hi, static_cast<double>(x - static_cast<long double>(hi))};
  }
}
template <typename A> long double to_real(A a) {
  if constexpr (std::is_same_v<A, long double>)
    return a;
  else
    return static_cast<long double>(a.hi) + static_cast<long double>(a.lo);
}

/// pi as a double-double.
inline constexpr dd pi_dd{0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53};

/// cos and sin of pi g / d for |g| <= d / 4, by their Taylor series in double-double.
inline std::pair<dd, dd> cos_sin_small(long long g, long long d) {
  double const hi{static_cast<double>(g) / static_cast<double>(d)};
  // the remainder of g - hi d is exact in one fma (g and d are exact doubles)
  double const lo{std::fma(-hi, static_cast<double>(d), static_cast<double>(g)) /
                  static_cast<double>(d)};
  dd const x{pi_dd * quick_two_sum(hi, lo)};
  dd const x2{x * x};
  dd c{1, 0}, s{x}, term_c{1, 0}, term_s{x};
  for (int k{1}; k < 40 && std::abs(term_s.hi) + std::abs(term_c.hi) > 1e-40; ++k) {
    term_c = -(term_c * x2) / static_cast<double>((2 * k - 1) * (2 * k));
    term_s = -(term_s * x2) / static_cast<double>((2 * k) * (2 * k + 1));
    c += term_c;
    s += term_s;
  }
  return {c, s};
}

/// cos(pi p / q) and sin(pi p / q); p is reduced in integer arithmetic to
/// k pi/2 + pi g / (4q) with |g| <= q, so the series only sees |angle| <= pi/4.
template <typename A = acc> std::pair<A, A> cos_sin_pi(std::size_t p, std::size_t q) {
  if constexpr (std::is_same_v<A, long double>) {
    long double const a{pi * static_cast<long double>(p % (2 * q)) / static_cast<long double>(q)};
    return {std::cos(a), std::sin(a)};
  } else {
    auto const m{static_cast<long long>(4 * (p % (2 * q)))};
    auto const d{static_cast<long long>(4 * q)};
    auto const half{static_cast<long long>(2 * q)};
    long long const k{(m + static_cast<long long>(q)) / half}; // nearest multiple of pi/2
    auto const [c, s]{cos_sin_small(m - k * half, d)};
    switch (k % 4) {
    case 0:
      return {c, s};
    case 1:
      return {-s, c};
    case 2:
      return {-c, -s};
    default:
      return {s, -c};
    }
  }
}

} // namespace detail

/// 1D periodic DFT with the given exponent sign (-1 forward, +1 backward).
inline std::vector<complex> dft(std::vector<complex> const &x, int sign = -1) {
  using detail::acc;
  std::size_t const n{x.size()};
  // Table of the n roots of unity; (j*k) mod n indexes it exactly.
  std::vector<std::pair<acc, acc>> roots(n);
  for (std::size_t m{0}; m < n; ++m) {
    auto [c, s]{detail::cos_sin_pi(2 * m, n)};
    roots[m] = {c, sign < 0 ? -s : s};
  }
  std::vector<std::pair<acc, acc>> xs(n);
  for (std::size_t j{0}; j < n; ++j)
    xs[j] = {detail::to_acc(x[j].real()), detail::to_acc(x[j].imag())};
  std::vector<complex> y(n);
  for (std::size_t k{0}; k < n; ++k) {
    acc re{}, im{};
    std::size_t m{0};
    for (std::size_t j{0}; j < n; ++j) {
      auto const &[xr, xi]{xs[j]};
      auto const &[c, s]{roots[m]};
      re += xr * c - xi * s;
      im += xr * s + xi * c;
      m += k;
      if (m >= n)
        m -= n;
    }
    y[k] = {detail::to_real(re), detail::to_real(im)};
  }
  return y;
}

/// cos(pi p / q) and sin(pi p / q) in the accumulation type, with p reduced
/// modulo 2q in integer arithmetic, so the argument stays in [0, 2 pi) for any size.
inline detail::acc cos_pi(std::size_t p, std::size_t q) { return detail::cos_sin_pi(p, q).first; }
inline detail::acc sin_pi(std::size_t p, std::size_t q) { return detail::cos_sin_pi(p, q).second; }

/// 1D real-to-real transform in the FFTW conventions.
inline std::vector<real> r2r(std::vector<real> const &x, numsim::fft::axis_kind kind) {
  using detail::acc;
  using numsim::fft::axis_kind;
  std::size_t const n{x.size()};
  if (n == 0)
    return {};
  std::vector<acc> xs(n);
  for (std::size_t j{0}; j < n; ++j)
    xs[j] = detail::to_acc(2 * x[j]);
  std::vector<real> y(n, 0);
  for (std::size_t k{0}; k < n; ++k) {
    acc sum{};
    acc const first{detail::to_acc(x[0])};
    acc const last{detail::to_acc(x[n - 1])};
    acc const alternating_last{(k % 2 == 0) ? last : -last};
    switch (kind) {
    case axis_kind::dct1: // REDFT00, n >= 2
      if (n < 2)
        throw std::invalid_argument("dct1 needs n >= 2");
      sum = first + alternating_last;
      for (std::size_t j{1}; j + 1 < n; ++j)
        sum += xs[j] * cos_pi(j * k, n - 1);
      break;
    case axis_kind::dct2: // REDFT10
      for (std::size_t j{0}; j < n; ++j)
        sum += xs[j] * cos_pi((2 * j + 1) * k, 2 * n);
      break;
    case axis_kind::dct3: // REDFT01
      sum = first;
      for (std::size_t j{1}; j < n; ++j)
        sum += xs[j] * cos_pi(j * (2 * k + 1), 2 * n);
      break;
    case axis_kind::dct4: // REDFT11
      for (std::size_t j{0}; j < n; ++j)
        sum += xs[j] * cos_pi((2 * j + 1) * (2 * k + 1), 4 * n);
      break;
    case axis_kind::dst1: // RODFT00
      for (std::size_t j{0}; j < n; ++j)
        sum += xs[j] * sin_pi((j + 1) * (k + 1), n + 1);
      break;
    case axis_kind::dst2: // RODFT10
      for (std::size_t j{0}; j < n; ++j)
        sum += xs[j] * sin_pi((2 * j + 1) * (k + 1), 2 * n);
      break;
    case axis_kind::dst3: // RODFT01
      sum = alternating_last;
      for (std::size_t j{0}; j + 1 < n; ++j)
        sum += xs[j] * sin_pi((j + 1) * (2 * k + 1), 2 * n);
      break;
    case axis_kind::dst4: // RODFT11
      for (std::size_t j{0}; j < n; ++j)
        sum += xs[j] * sin_pi((2 * j + 1) * (2 * k + 1), 4 * n);
      break;
    case axis_kind::periodic:
    case axis_kind::identity:
      throw std::invalid_argument("r2r: not a real-to-real kind");
    }
    y[k] = detail::to_real(sum);
  }
  return y;
}

/// Applies a 1D transform `f` along `axis` of a row-major grid with
/// `components` interleaved values per point (the library's AoS layout).
/// `f` maps a line (std::vector<V>) to a line of possibly different length;
/// the result grid has extent `out_extent` along `axis`.
template <typename V, std::size_t Dim, typename F>
std::vector<V> along_axis(std::vector<V> const &data, std::array<std::size_t, Dim> const &extents,
                          std::size_t components, std::size_t axis, std::size_t out_extent, F &&f) {
  std::size_t outer{1}, inner{components};
  for (std::size_t d{0}; d < axis; ++d)
    outer *= extents[d];
  for (std::size_t d{axis + 1}; d < Dim; ++d)
    inner *= extents[d];
  std::size_t const n{extents[axis]};
  std::vector<V> out(outer * out_extent * inner);
  std::vector<V> line(n);
  for (std::size_t o{0}; o < outer; ++o) {
    for (std::size_t i{0}; i < inner; ++i) {
      for (std::size_t j{0}; j < n; ++j)
        line[j] = data[(o * n + j) * inner + i];
      auto const res{f(line)};
      for (std::size_t j{0}; j < out_extent; ++j)
        out[(o * out_extent + j) * inner + i] = res[j];
    }
  }
  return out;
}

} // namespace ref

#endif // NUMSIM_FFT_TESTS_REFERENCE_DFT_H
