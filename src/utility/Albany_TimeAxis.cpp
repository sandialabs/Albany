//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_TimeAxis.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace Albany {

namespace {

std::string str (const double d) {
  std::ostringstream ss;
  ss.precision(17);
  ss << d;
  return ss.str();
}

} // anonymous namespace

TimeAxis::Interpolation
TimeAxis::interpolationFromString (const std::string& s)
{
  if (s=="Linear")             return Interpolation::Linear;
  if (s=="Piecewise Constant") return Interpolation::PiecewiseConstant;
  if (s=="Closest")            return Interpolation::Closest;
  if (s=="Exact")              return Interpolation::Exact;
  throw std::invalid_argument("Error! Invalid time interpolation '" + s + "'.\n"
                              "  Valid choices: 'Linear', 'Piecewise Constant', 'Closest', 'Exact'.\n");
}

TimeAxis::OutOfRange
TimeAxis::outOfRangeFromString (const std::string& s)
{
  if (s=="Clamp") return OutOfRange::Clamp;
  if (s=="Error") return OutOfRange::Error;
  throw std::invalid_argument("Error! Invalid out-of-range policy '" + s + "'.\n"
                              "  Valid choices: 'Clamp', 'Error'.\n");
}

std::string TimeAxis::toString (const Interpolation interp)
{
  switch (interp) {
    case Interpolation::Linear:            return "Linear";
    case Interpolation::PiecewiseConstant: return "Piecewise Constant";
    case Interpolation::Closest:           return "Closest";
    case Interpolation::Exact:             return "Exact";
  }
  return "";
}

std::string TimeAxis::toString (const OutOfRange oor)
{
  switch (oor) {
    case OutOfRange::Clamp: return "Clamp";
    case OutOfRange::Error: return "Error";
  }
  return "";
}

TimeAxis::TimeAxis (const std::vector<double>& file_times)
 : TimeAxis (file_times, Options())
{
  // Nothing to do here
}

TimeAxis::TimeAxis (const std::vector<double>& file_times, const Options& opts)
 : m_opts (opts)
{
  if (file_times.empty()) {
    throw std::invalid_argument("Error! A time series needs at least one stored time.\n");
  }
  if (not (opts.scale>0)) {
    throw std::invalid_argument("Error! The time scale must be positive (got " + str(opts.scale) + ").\n");
  }
  if (not (opts.rel_tolerance>=0)) {
    throw std::invalid_argument("Error! The time tolerance must be non-negative (got " + str(opts.rel_tolerance) + ").\n");
  }
  if (opts.period<0) {
    throw std::invalid_argument("Error! The period must be non-negative (got " + str(opts.period) + ").\n");
  }

  m_times.reserve(file_times.size());
  for (const auto ft : file_times) {
    m_times.push_back(opts.scale*ft + opts.offset);
  }
  for (std::size_t k=1; k<m_times.size(); ++k) {
    if (not (m_times[k]>m_times[k-1])) {
      throw std::invalid_argument("Error! The stored times must increase strictly.\n"
                                  "  - stored time " + std::to_string(k-1) + ": " + str(m_times[k-1]) + "\n"
                                  "  - stored time " + std::to_string(k)   + ": " + str(m_times[k]) + "\n");
    }
  }

  // Tolerance relative to the length of the record (or of the period)
  const double length = opts.period>0 ? opts.period : m_times.back()-m_times.front();
  const double ref = length>0 ? length : std::max(1.0,std::abs(m_times.front()));
  m_tol = opts.rel_tolerance*ref;

  if (opts.period>0) {
    const double t0 = opts.period_start;
    const double t1 = opts.period_start + opts.period;
    if (m_times.front()<t0-m_tol or m_times.back()>=t1-m_tol) {
      throw std::invalid_argument("Error! With a period, all the stored times must be in [Period Start, Period Start + Period).\n"
                                  "  - period start, period: " + str(t0) + ", " + str(opts.period) + "\n"
                                  "  - first, last stored time: " + str(m_times.front()) + ", " + str(m_times.back()) + "\n");
    }
  }
}

double TimeAxis::wrap (const double t) const
{
  if (not (m_opts.period>0)) {
    return t;
  }
  const double P = m_opts.period;
  double tw = m_opts.period_start + std::fmod(t-m_opts.period_start,P);
  if (tw<m_opts.period_start) {
    tw += P;
  }
  // A time a hair below the end of the period is the start of the next one
  if (tw>=m_opts.period_start+P-m_tol) {
    tw -= P;
  }
  return tw;
}

int TimeAxis::lastIndexNotAfter (const double t) const
{
  // First stored time > t, minus one
  auto it = std::upper_bound(m_times.begin(),m_times.end(),t);
  return static_cast<int>(it-m_times.begin()) - 1;
}

int TimeAxis::exactIndex (const double t) const
{
  const double tw = wrap(t);
  const int k = lastIndexNotAfter(tw);
  for (int j : {k, k+1}) {
    if (j>=0 and j<numTimes() and std::abs(m_times[j]-tw)<=m_tol) {
      return j;
    }
  }
  if (m_opts.period>0) {
    // The first stored time, seen from the end of the previous period
    if (std::abs(m_times.front()+m_opts.period-tw)<=m_tol) {
      return 0;
    }
  }
  return -1;
}

TimeAxis::Bracket TimeAxis::bracket (const double t) const
{
  const int N = numTimes();
  Bracket b;

  // A time within the tolerance of a stored time is that stored time
  const int exact = exactIndex(t);
  if (exact>=0) {
    b.k0 = b.k1 = exact;
    return b;
  }

  const double tw = wrap(t);
  const int k = lastIndexNotAfter(tw);

  if (m_opts.period>0) {
    // NOTE: with a period, tw = wrap(t) is always in [t_s, t_s+P) (t_s = Period Start,
    //       P = Period), and so are all the stored times (checked in the constructor).
    //       So k<0 means that tw is before the first stored time, i.e., between the last stored
    //       time of the previous period (t_{N-1}-P) and t_0; k==N-1 means that tw is after the
    //       last stored time, i.e., between t_{N-1} and the first stored time of the next
    //       period (t_0+P). Either way, the bracket wraps around the period. Otherwise tw is
    //       strictly between t_k and t_{k+1}. Also, tw is not a stored time (see above), and
    //       N==1 gives a constant.
    int k0 = k, k1 = k+1;
    double t_k0, t_k1;
    if (k<0) {
      k0 = N-1; k1 = 0;
      t_k0 = m_times[N-1]-m_opts.period; t_k1 = m_times[0];
    } else if (k==N-1) {
      k0 = N-1; k1 = 0;
      t_k0 = m_times[N-1]; t_k1 = m_times[0]+m_opts.period;
    } else {
      t_k0 = m_times[k0]; t_k1 = m_times[k1];
    }
    switch (m_opts.interpolation) {
      case Interpolation::Linear:
        b.k0 = k0; b.k1 = k1;
        b.alpha = N==1 ? 0 : (tw-t_k0)/(t_k1-t_k0);
        if (b.k0==b.k1) b.alpha = 0;
        break;
      case Interpolation::PiecewiseConstant:
        b.k0 = b.k1 = k0;
        break;
      case Interpolation::Closest:
      case Interpolation::Exact:
        b.k0 = b.k1 = (tw-t_k0 <= t_k1-tw) ? k0 : k1;
        break;
    }
    return b;
  }

  // Outside the stored range
  if (k<0 or k==N-1) {
    // Here t is not within the tolerance of t_0 or t_{N-1}, so it is out of range
    if (m_opts.out_of_range==OutOfRange::Error) {
      throw std::out_of_range("Error! Time " + str(t) + " is outside the stored times [" +
                              str(m_times.front()) + ", " + str(m_times.back()) + "].\n");
    }
    b.k0 = b.k1 = (k<0 ? 0 : N-1);
    b.out_of_range = true;
    return b;
  }

  // Strictly between t_k and t_{k+1}
  switch (m_opts.interpolation) {
    case Interpolation::Linear:
      b.k0 = k; b.k1 = k+1;
      b.alpha = (tw-m_times[k])/(m_times[k+1]-m_times[k]);
      break;
    case Interpolation::PiecewiseConstant:
      b.k0 = b.k1 = k;
      break;
    case Interpolation::Closest:
    case Interpolation::Exact:
      b.k0 = b.k1 = (tw-m_times[k] <= m_times[k+1]-tw) ? k : k+1;
      break;
  }
  return b;
}

} // namespace Albany
