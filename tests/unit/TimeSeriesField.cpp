//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests for TimeSeriesField, with a reader that holds the snapshots in memory:
//  - the values are blended in time from the remapped snapshots, also for a nonlinear remapper
//  - each snapshot is remapped once per bracket, in forward and in backward sweeps,
//    and again after a new remapper is set
//  - out-of-range times follow the time axis options
//  - IdentityFieldRemapper copies, and exposes the identity operator

#include "Albany_CommUtils.hpp"
#include "Albany_IdentityFieldRemapper.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_TimeSeriesField.hpp"

#include "Teuchos_UnitTestHarness.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace {

using namespace Albany;

constexpr int num_local = 5;
constexpr int num_comps = 2;
constexpr double tol = 1e-12;

// Value of the snapshot k, component j, at the global entry g
double snapshot_value (const int k, const int j, const GO g) {
  return 10.0*(k+1) + j + 0.001*g;
}

Teuchos::RCP<const Thyra_VectorSpace> create_vs () {
  auto comm = getDefaultComm();
  Teuchos::Array<GO> gids(num_local);
  for (int i=0; i<num_local; ++i) {
    gids[i] = comm->getRank()*num_local + i;
  }
  return createVectorSpace(comm,gids);
}

class MemoryReader : public TimeSeriesReader
{
public:
  MemoryReader (const Teuchos::RCP<const Thyra_VectorSpace>& vs, const std::vector<double>& times)
   : m_vs (vs), m_times (times) {}

  std::vector<double> fileTimes () const override { return m_times; }
  int numComponents () const override { return num_comps; }
  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_vs; }

  void read (const int step, Thyra_MultiVector& values) const override {
    ++num_reads;
    const auto gids = getGlobalElements(m_vs);
    auto data = getNonconstLocalData(values);
    for (int j=0; j<num_comps; ++j) {
      for (int i=0; i<gids.size(); ++i) {
        data[j][i] = snapshot_value(step,j,gids[i]);
      }
    }
  }

  mutable int num_reads = 0;
private:
  Teuchos::RCP<const Thyra_VectorSpace> m_vs;
  std::vector<double> m_times;
};

// A nonlinear remapper on the same space: dst = min(src,cap)
class ClipRemapper : public FieldRemapper
{
public:
  ClipRemapper (const Teuchos::RCP<const Thyra_VectorSpace>& vs, const double cap)
   : m_vs (vs), m_cap (cap) {}

  Teuchos::RCP<const Thyra_VectorSpace> sourceSpace () const override { return m_vs; }
  Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const override { return m_vs; }

  void remap (const Thyra_MultiVector& src, Thyra_MultiVector& dst) const override {
    const auto s = getLocalData(src);
    auto d = getNonconstLocalData(dst);
    for (int j=0; j<s.size(); ++j) {
      for (int i=0; i<s[j].size(); ++i) {
        d[j][i] = std::min(s[j][i],m_cap);
      }
    }
  }

  double cap () const { return m_cap; }
private:
  Teuchos::RCP<const Thyra_VectorSpace> m_vs;
  double m_cap;
};

// Check values against (1-alpha)*R(s[k0]) + alpha*R(s[k1]), with R=min(.,cap)
bool check_values (const Thyra_MultiVector& values, const int k0, const int k1,
                   const double alpha, const double cap, std::ostream& out)
{
  const auto vs = values.range();
  const auto gids = getGlobalElements(vs);
  const auto data = getLocalData(values);
  bool ok = true;
  for (int j=0; j<num_comps; ++j) {
    for (int i=0; i<gids.size(); ++i) {
      const double r0 = std::min(snapshot_value(k0,j,gids[i]),cap);
      const double r1 = std::min(snapshot_value(k1,j,gids[i]),cap);
      const double expected = (1-alpha)*r0 + alpha*r1;
      if (std::abs(data[j][i]-expected)>tol*std::max(1.0,std::abs(expected))) {
        out << "  wrong value: comp " << j << ", gid " << gids[i] << ": "
            << data[j][i] << " (expected " << expected << ")\n";
        ok = false;
      }
    }
  }
  return ok;
}

} // anonymous namespace

TEUCHOS_UNIT_TEST(TimeSeriesField, BlendRemappedSnapshots)
{
  auto vs = create_vs();
  const std::vector<double> times = {0,1,2,3};
  auto reader = Teuchos::rcp(new MemoryReader(vs,times));

  // The cap is between the values of snapshots 1 and 2, so that remap(blend) != blend(remap)
  const double cap = 25.0;
  auto remapper = Teuchos::rcp(new ClipRemapper(vs,cap));
  TimeSeriesField f("forcing",reader,TimeAxis::Options(),remapper);
  TEST_EQUALITY (reader->num_reads,4);   // all snapshots read at construction
  TEST_EQUALITY (f.numComponents(),num_comps);
  TEST_EQUALITY (f.numRemaps(),0);

  auto values = Thyra::createMembers(f.targetSpace(),num_comps);

  // Forward sweep: each snapshot is remapped once
  for (int i=1; i<30; ++i) {
    const double t = 0.1*i;
    const auto b = f.evaluate(t,*values);
    TEST_ASSERT (check_values(*values,b.k0,b.k1,b.alpha,cap,out));
    // The stored times are the integers
    if (b.k0==b.k1) {
      TEST_ASSERT (std::abs(t-b.k0)<1e-9);
    } else {
      TEST_EQUALITY (b.k1,b.k0+1);
      TEST_ASSERT (std::abs(b.alpha-(t-b.k0))<1e-9);
    }
  }
  TEST_EQUALITY (f.numRemaps(),4);

  // Backward sweep (e.g., an adjoint): the cache holds snapshots 2 and 3, so only 1 and 0 are remapped
  for (int i=29; i>0; --i) {
    const auto b = f.evaluate(0.1*i,*values);
    TEST_ASSERT (check_values(*values,b.k0,b.k1,b.alpha,cap,out));
  }
  TEST_EQUALITY (f.numRemaps(),6);

  // At a stored time, a single snapshot (cached here)
  {
    const auto b = f.evaluate(1.0,*values);
    TEST_EQUALITY (b.k0,1);
    TEST_EQUALITY (b.k1,1);
    TEST_ASSERT (check_values(*values,1,1,0.0,cap,out));
    TEST_EQUALITY (f.numRemaps(),6);
  }

  // At t=1.5, s[1]~20 is below the cap and s[2]~30 above it: the result is the blend of the
  // remapped snapshots, ~(20+25)/2, and not the remapped blend, min(~25,25).
  // The cache holds snapshots 0 and 1, so only 2 is remapped.
  {
    const auto b = f.evaluate(1.5,*values);
    TEST_EQUALITY (b.k0,1);
    TEST_EQUALITY (b.k1,2);
    TEST_ASSERT (check_values(*values,1,2,0.5,cap,out));
    TEST_EQUALITY (f.numRemaps(),7);
  }

  // A new remapper drops the cache. With a higher cap, the values change accordingly
  const double new_cap = 1e10;
  f.setRemapper(Teuchos::rcp(new ClipRemapper(vs,new_cap)));
  {
    const auto b = f.evaluate(2.25,*values);
    TEST_ASSERT (check_values(*values,2,3,0.25,new_cap,out));
    TEST_EQUALITY (b.k0,2);
    TEST_EQUALITY (f.numRemaps(),9);
  }
  TEST_EQUALITY (reader->num_reads,4);   // the snapshots are never read again
}

TEUCHOS_UNIT_TEST(TimeSeriesField, OutOfRange)
{
  auto vs = create_vs();
  auto reader = Teuchos::rcp(new MemoryReader(vs,{0,1}));
  auto remapper = Teuchos::rcp(new IdentityFieldRemapper(vs));
  auto values = Thyra::createMembers(vs,num_comps);
  const double no_cap = 1e10;

  // Clamp (default): the last snapshot, and the bracket says so
  TimeSeriesField clamp("f",reader,TimeAxis::Options(),remapper);
  const auto b = clamp.evaluate(5.0,*values);
  TEST_ASSERT (b.out_of_range);
  TEST_ASSERT (check_values(*values,1,1,0.0,no_cap,out));

  // Error
  TimeAxis::Options opts;
  opts.out_of_range = TimeAxis::OutOfRange::Error;
  TimeSeriesField error("f",reader,opts,remapper);
  TEST_THROW (error.evaluate(5.0,*values),std::out_of_range);
  TEST_THROW (error.evaluate(-1.0,*values),std::out_of_range);

  // Wrong number of columns
  auto bad = Thyra::createMembers(vs,num_comps+1);
  TEST_THROW (clamp.evaluate(0.5,*bad),std::invalid_argument);
}

TEUCHOS_UNIT_TEST(TimeSeriesField, IdentityRemapper)
{
  auto vs = create_vs();
  IdentityFieldRemapper id(vs);
  TEST_ASSERT (id.isIdentity());
  TEST_ASSERT (id.sourceSpace()==vs);
  TEST_ASSERT (id.targetSpace()==vs);

  auto src = Thyra::createMembers(vs,num_comps);
  auto dst = Thyra::createMembers(vs,num_comps);
  MemoryReader reader(vs,{0});
  reader.read(0,*src);
  id.remap(*src,*dst);
  TEST_ASSERT (check_values(*dst,0,0,0.0,1e10,out));

  auto op = id.linearOp();
  TEST_ASSERT (Teuchos::nonnull(op));
  TEST_ASSERT (op->range()->isCompatible(*vs));
  TEST_ASSERT (op->domain()->isCompatible(*vs));

  // A remapper from another space is rejected
  auto comm = getDefaultComm();
  auto reader2 = Teuchos::rcp(new MemoryReader(vs,{0}));
  Teuchos::Array<GO> gids(1,comm->getRank());
  auto small_vs = createVectorSpace(comm,gids);
  TEST_THROW (TimeSeriesField("f",reader2,TimeAxis::Options(),Teuchos::rcp(new IdentityFieldRemapper(small_vs))),
              std::invalid_argument);
}
