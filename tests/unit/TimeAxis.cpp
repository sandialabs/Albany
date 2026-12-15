//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests for TimeAxis: every interpolation mode, clamping and errors at both ends,
// the time tolerance, conversion from file time to model time, and periodic records.

#include "Albany_TimeAxis.hpp"

#include <Teuchos_UnitTestHarness.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace Albany
{

namespace {

using TA = TimeAxis;
using Interp = TA::Interpolation;

// A record with uneven spacing
const std::vector<double> file_times = {2015, 2016, 2017, 2020};

TA::Bracket bracket (const int k0, const int k1, const double alpha, const bool oor = false) {
  TA::Bracket b;
  b.k0 = k0; b.k1 = k1; b.alpha = alpha; b.out_of_range = oor;
  return b;
}

// Same stored times, same alpha within tol
bool same (const TA::Bracket& b, const TA::Bracket& expected, const double tol = 1e-12) {
  return b.k0==expected.k0 and b.k1==expected.k1 and
         std::abs(b.alpha-expected.alpha)<=tol and b.out_of_range==expected.out_of_range;
}

} // anonymous namespace

TEUCHOS_UNIT_TEST(TimeAxis, Linear)
{
  TA ax(file_times);
  TEST_EQUALITY (ax.numTimes(),4);
  TEST_FLOATING_EQUALITY (ax.tolerance(),5e-10,1e-12);  // 1e-10 * (2020-2015)

  TEST_ASSERT (same(ax.bracket(2015.5),bracket(0,1,0.5)));
  TEST_ASSERT (same(ax.bracket(2018.5),bracket(2,3,0.5)));

  // At a stored time: one snapshot, also within the tolerance on either side
  TEST_ASSERT (ax.bracket(2016)==bracket(1,1,0));
  TEST_ASSERT (ax.bracket(2016-1e-12)==bracket(1,1,0));
  TEST_ASSERT (ax.bracket(2016+1e-12)==bracket(1,1,0));

  // Last stored time, and a hair past it (e.g., after a units conversion): not out of range
  TEST_ASSERT (ax.bracket(2020)==bracket(3,3,0));
  TEST_ASSERT (ax.bracket(2020+1e-12)==bracket(3,3,0));
}

TEUCHOS_UNIT_TEST(TimeAxis, OutOfRange)
{
  // Clamp (default)
  TA clamp(file_times);
  TEST_ASSERT (clamp.bracket(2030)==bracket(3,3,0,true));
  TEST_ASSERT (clamp.bracket(2000)==bracket(0,0,0,true));
  TEST_ASSERT (clamp.bracket(2015-1e-12)==bracket(0,0,0,false));  // within tol

  // Error
  TA::Options opts;
  opts.out_of_range = TA::OutOfRange::Error;
  TA error(file_times,opts);
  TEST_THROW (error.bracket(2021),std::out_of_range);
  TEST_THROW (error.bracket(2014.9),std::out_of_range);
  TEST_NOTHROW (error.bracket(2020+1e-12));
  TEST_NOTHROW (error.bracket(2015-1e-12));
}

TEUCHOS_UNIT_TEST(TimeAxis, PiecewiseConstantAndClosest)
{
  TA::Options opts;
  opts.interpolation = Interp::PiecewiseConstant;
  TA pc(file_times,opts);
  TEST_ASSERT (pc.bracket(2016.99)==bracket(1,1,0));
  TEST_ASSERT (pc.bracket(2017-1e-13)==bracket(2,2,0));  // snapped to 2017
  TEST_ASSERT (pc.bracket(2019)==bracket(2,2,0));

  opts.interpolation = Interp::Closest;
  TA cl(file_times,opts);
  TEST_ASSERT (cl.bracket(2018.4)==bracket(2,2,0));
  TEST_ASSERT (cl.bracket(2018.6)==bracket(3,3,0));
  TEST_ASSERT (cl.bracket(2015.5)==bracket(0,0,0));      // ties go to the earlier time

  // Exact behaves like Closest; exactIndex finds stored times only
  opts.interpolation = Interp::Exact;
  TA ex(file_times,opts);
  TEST_ASSERT (ex.bracket(2018.6)==bracket(3,3,0));
  TEST_EQUALITY (ex.exactIndex(2017),2);
  TEST_EQUALITY (ex.exactIndex(2017+1e-12),2);
  TEST_EQUALITY (ex.exactIndex(2017.5),-1);
  TEST_EQUALITY (ex.exactIndex(2030),-1);
}

TEUCHOS_UNIT_TEST(TimeAxis, ScaleAndOffset)
{
  // File times in days since 2015-01-01 (365-day years), model time in years
  TA::Options opts;
  opts.scale  = 1.0/365;
  opts.offset = 2015;
  TA ax({0,365,730},opts);
  TEST_FLOATING_EQUALITY (ax.times()[1],2016.0,1e-14);
  TEST_ASSERT (same(ax.bracket(2016.25),bracket(1,2,0.25)));
}

TEUCHOS_UNIT_TEST(TimeAxis, SingleTime)
{
  TA ax({5.0});
  TEST_FLOATING_EQUALITY (ax.tolerance(),5e-10,1e-12);  // relative to |t_0|
  TEST_ASSERT (ax.bracket(5)==bracket(0,0,0));
  TEST_ASSERT (ax.bracket(7)==bracket(0,0,0,true));
  TEST_ASSERT (ax.bracket(3)==bracket(0,0,0,true));
}

TEUCHOS_UNIT_TEST(TimeAxis, Periodic)
{
  // Monthly climatology, stored at mid-month, with period 1 (year)
  TA::Options opts;
  opts.period = 1.0;
  opts.period_start = 0.0;
  std::vector<double> months;
  for (int i=0; i<12; ++i) {
    months.push_back((i+0.5)/12);
  }
  TA ax(months,opts);

  TEST_ASSERT (same(ax.bracket((0.5+0.25)/12),bracket(0,1,0.25)));
  // Between December and January, across the period boundary, from both sides
  TEST_ASSERT (same(ax.bracket(0.0),bracket(11,0,0.5)));
  TEST_ASSERT (same(ax.bracket(1.0-0.25/12),bracket(11,0,0.25)));
  TEST_ASSERT (same(ax.bracket(0.25/12),bracket(11,0,0.75)));
  // Other periods, also before the period start
  TEST_ASSERT (ax.bracket(5.0+3.5/12)==bracket(3,3,0));
  TEST_ASSERT (same(ax.bracket(-1.0+(0.5+0.25)/12),bracket(0,1,0.25)));
  TEST_ASSERT (not ax.bracket(1e6+0.3).out_of_range);
  TEST_EQUALITY (ax.exactIndex(2.0+11.5/12),11);

  opts.interpolation = Interp::PiecewiseConstant;
  TA pc(months,opts);
  TEST_ASSERT (pc.bracket(0.01)==bracket(11,11,0));   // still December of the previous year

  opts.interpolation = Interp::Closest;
  TA cl(months,opts);
  TEST_ASSERT (cl.bracket(1.01)==bracket(0,0,0));     // January of the next year
  TEST_ASSERT (cl.bracket(0.93)==bracket(11,11,0));

  // A single stored time is a constant
  TA::Options opts1;
  opts1.period = 1.0;
  TA one({0.25},opts1);
  TEST_ASSERT (one.bracket(3.7)==bracket(0,0,0));
}

TEUCHOS_UNIT_TEST(TimeAxis, InvalidInputs)
{
  TEST_THROW (TA(std::vector<double>{}),std::invalid_argument);
  TEST_THROW (TA({1,1}),std::invalid_argument);
  TEST_THROW (TA({2,1}),std::invalid_argument);

  TA::Options opts;
  opts.scale = -1;
  TEST_THROW (TA({1,2},opts),std::invalid_argument);

  // Stored times must fit in one period
  TA::Options popts;
  popts.period = 1;
  TEST_THROW (TA({0.5,1.5},popts),std::invalid_argument);
  TEST_THROW (TA({-0.5,0.5},popts),std::invalid_argument);

  TEST_THROW (TA::interpolationFromString("Cubic"),std::invalid_argument);
  TEST_THROW (TA::outOfRangeFromString("Extrapolate"),std::invalid_argument);
  TEST_ASSERT (TA::interpolationFromString("Piecewise Constant")==Interp::PiecewiseConstant);
  TEST_ASSERT (TA::outOfRangeFromString("Error")==TA::OutOfRange::Error);
  for (auto i : {Interp::Linear, Interp::PiecewiseConstant, Interp::Closest, Interp::Exact}) {
    TEST_ASSERT (TA::interpolationFromString(TA::toString(i))==i);
  }
}

} // namespace Albany
