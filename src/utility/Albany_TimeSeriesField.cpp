//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_TimeSeriesField.hpp"

#include "Albany_ThyraUtils.hpp"

#include <Teuchos_TestForException.hpp>

#include <stdexcept>

namespace Albany {

namespace {

std::vector<double>
checkedFileTimes (const std::string& name, const Teuchos::RCP<const TimeSeriesReader>& reader)
{
  TEUCHOS_TEST_FOR_EXCEPTION (reader.is_null(), std::invalid_argument,
      "Error! Invalid reader for time series field '" << name << "'.\n");
  return reader->fileTimes();
}

} // anonymous namespace

TimeSeriesField::
TimeSeriesField (const std::string& name,
                 const Teuchos::RCP<const TimeSeriesReader>& reader,
                 const TimeAxis::Options& time_options,
                 const Teuchos::RCP<const FieldRemapper>& remapper)
 : m_name     (name)
 , m_reader   (reader)
 , m_axis     (checkedFileTimes(name,reader), time_options)
 , m_remapper (remapper)
 , m_num_components (reader->numComponents())
{
  TEUCHOS_TEST_FOR_EXCEPTION (m_num_components<1, std::invalid_argument,
      "Error! Time series field '" << m_name << "' has no components.\n");
  checkRemapper(m_remapper);

  // Read all the snapshots once
  const auto vs = m_reader->sourceSpace();
  const int num_times = m_axis.numTimes();
  m_snapshots.resize(num_times);
  for (int k=0; k<num_times; ++k) {
    m_snapshots[k] = Thyra::createMembers(vs,m_num_components);
    m_reader->read(k,*m_snapshots[k]);
  }
}

void TimeSeriesField::
checkRemapper (const Teuchos::RCP<const FieldRemapper>& remapper) const
{
  TEUCHOS_TEST_FOR_EXCEPTION (remapper.is_null(), std::invalid_argument,
      "Error! Invalid remapper for time series field '" << m_name << "'.\n");
  TEUCHOS_TEST_FOR_EXCEPTION (not sameAs(remapper->sourceSpace(),m_reader->sourceSpace()), std::invalid_argument,
      "Error! The remapper of time series field '" << m_name << "' does not map from the reader's space.\n");
}

void TimeSeriesField::
setRemapper (const Teuchos::RCP<const FieldRemapper>& remapper)
{
  checkRemapper(remapper);
  m_remapper = remapper;

  // The cached values are on the old target space
  for (auto& slot : m_cache) {
    slot.k = -1;
    slot.values = Teuchos::null;
  }
}

const Thyra_MultiVector& TimeSeriesField::
remapped (const int k, const int keep)
{
  ++m_lru_clock;
  for (auto& slot : m_cache) {
    if (slot.k==k) {
      slot.last_use = m_lru_clock;
      return *slot.values;
    }
  }

  // Overwrite an empty slot if there is one, or else the least recently used one,
  // unless it holds s[keep] (at most one slot does, so the other one is free).
  auto lru = [&](const CacheSlot& a, const CacheSlot& b) {
    if (a.k==-1 or b.k==-1) return a.k==-1;
    return a.last_use<b.last_use;
  };
  auto& first  = lru(m_cache[0],m_cache[1]) ? m_cache[0] : m_cache[1];
  auto& second = &first==&m_cache[0] ? m_cache[1] : m_cache[0];
  auto& slot = (first.k!=keep or keep==-1) ? first : second;
  if (slot.values.is_null()) {
    slot.values = Thyra::createMembers(m_remapper->targetSpace(),m_num_components);
  }
  m_remapper->remap(*m_snapshots[k],*slot.values);
  slot.k = k;
  slot.last_use = m_lru_clock;
  ++m_num_remaps;
  return *slot.values;
}

TimeAxis::Bracket TimeSeriesField::
evaluate (const double t, Thyra_MultiVector& values)
{
  TEUCHOS_TEST_FOR_EXCEPTION (values.domain()->dim()!=m_num_components, std::invalid_argument,
      "Error! Wrong number of columns when evaluating time series field '" << m_name << "'.\n"
      "  - expected: " << m_num_components << "\n"
      "  - got: " << values.domain()->dim() << "\n");

  TimeAxis::Bracket b;
  try {
    b = m_axis.bracket(t);
  } catch (const std::out_of_range& e) {
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::out_of_range,
        "Error! Cannot evaluate time series field '" << m_name << "'.\n" << e.what());
  }

  if (b.k0==b.k1 or b.alpha==0) {
    values.assign(remapped(b.k0,-1));
  } else {
    // NOTE: remapped(k1,k0) does not overwrite the slot holding R(s[k0])
    const auto& s0 = remapped(b.k0,b.k1);
    const auto& s1 = remapped(b.k1,b.k0);
    values.assign(s0);
    values.scale(1-b.alpha);
    values.update(b.alpha,s1);
  }
  return b;
}

} // namespace Albany
