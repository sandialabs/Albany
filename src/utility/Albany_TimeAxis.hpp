//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_TIME_AXIS_HPP
#define ALBANY_TIME_AXIS_HPP

#include <string>
#include <vector>

namespace Albany {

/*
 * The stored times of a time series, and the rules to evaluate the series at any time:
 * how to blend the snapshots at the stored times, and what to do outside the stored range.
 *
 * Times are converted once, at construction, from file time to model time:
 *   model time = scale * file time + offset
 *
 * At a time t, bracket(t) returns two stored times k0, k1 and a weight alpha, so that
 *   value(t) = (1-alpha)*s[k0] + alpha*s[k1]
 * where s[k] is the snapshot at the k-th stored time. A time within the tolerance of a
 * stored time t_k is treated as t_k (so, e.g., unit conversions don't move a time just
 * past the end of the record).
 *
 * With a period P>0, the record repeats every P: t is first brought into
 * [period_start, period_start+P), and blending between the last and the first stored
 * times wraps around. All stored times must then lie in [period_start, period_start+P).
 *
 * This class only depends on the standard library, so it can be tested on its own.
 */
class TimeAxis
{
public:
  enum class Interpolation {
    Linear,             // (1-alpha)*s[k] + alpha*s[k+1], with t_k <= t < t_{k+1}
    PiecewiseConstant,  // s[k], with t_k <= t < t_{k+1}
    Closest,            // s[k], with t_k the stored time closest to t
    Exact               // like Closest; callers check, e.g., that response times are stored times
  };

  enum class OutOfRange {
    Clamp,              // use the first/last snapshot before/after the stored range
    Error               // throw
  };

  struct Options {
    Interpolation interpolation = Interpolation::Linear;
    OutOfRange    out_of_range  = OutOfRange::Clamp;
    double        rel_tolerance = 1e-10;  // relative to the record length (or the period)
    double        scale         = 1.0;    // model time = scale * file time + offset
    double        offset        = 0.0;
    double        period        = 0.0;    // if >0, the record repeats with this period
    double        period_start  = 0.0;
  };

  struct Bracket {
    int    k0           = 0;
    int    k1           = 0;
    double alpha        = 0;     // weight of s[k1]
    bool   out_of_range = false; // t was outside the stored range, and was clamped

    bool operator== (const Bracket& rhs) const {
      return k0==rhs.k0 and k1==rhs.k1 and alpha==rhs.alpha and out_of_range==rhs.out_of_range;
    }
    bool operator!= (const Bracket& rhs) const { return not (*this==rhs); }
  };

  static Interpolation interpolationFromString (const std::string& s);
  static OutOfRange    outOfRangeFromString (const std::string& s);
  static std::string   toString (const Interpolation interp);
  static std::string   toString (const OutOfRange oor);

  // file_times: the stored times as they appear in the file (they must increase strictly)
  explicit TimeAxis (const std::vector<double>& file_times);
  TimeAxis (const std::vector<double>& file_times, const Options& opts);

  int numTimes () const { return static_cast<int>(m_times.size()); }

  // The stored times, in model time
  const std::vector<double>& times () const { return m_times; }

  const Options& options () const { return m_opts; }

  // Absolute tolerance used to compare times
  double tolerance () const { return m_tol; }

  // Snapshots to use at time t (model time). With OutOfRange::Error, throws std::out_of_range
  // if t is outside the stored range (by more than the tolerance).
  Bracket bracket (const double t) const;

  // Index of the stored time within the tolerance of t, or -1 if there is none
  int exactIndex (const double t) const;

private:
  // Bring t into [period_start, period_start+period) (no-op without a period)
  double wrap (const double t) const;

  // Index k of the last stored time <= t (or -1 if t < t_0)
  int lastIndexNotAfter (const double t) const;

  std::vector<double> m_times;
  Options             m_opts;
  double              m_tol;
};

} // namespace Albany

#endif // ALBANY_TIME_AXIS_HPP
