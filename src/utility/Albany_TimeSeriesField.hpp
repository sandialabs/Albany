//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#ifndef ALBANY_TIME_SERIES_FIELD_HPP
#define ALBANY_TIME_SERIES_FIELD_HPP

#include "Albany_TimeAxis.hpp"
#include "Albany_TimeSeriesReader.hpp"
#include "Albany_FieldRemapper.hpp"
#include "Albany_ThyraTypes.hpp"

#include <Teuchos_RCP.hpp>

#include <array>
#include <string>
#include <vector>

namespace Albany {

/*
 * A field known at a set of stored times, evaluated at any time t on a target layout.
 *
 * All the snapshots are read at construction, and kept on the reader's source space.
 * At time t, the two snapshots s[k0], s[k1] given by the time axis are remapped on the
 * target space (R = the remapper), and blended:
 *
 *   values = (1-alpha) * R(s[k0]) + alpha * R(s[k1])
 *
 * Remapping before blending keeps the properties of R (e.g., conservation or bounds)
 * even if R is nonlinear, since the blend is a convex combination.
 *
 * The two remapped snapshots are cached, so they are remapped again only when the bracket
 * moves to a new stored time, or after a new remapper is set (e.g., after mesh adaptation).
 * Random access in time is cheap, which an adjoint sweep (backward in time) needs.
 *
 * This class knows nothing about states or meshes.
 */
class TimeSeriesField
{
public:
  TimeSeriesField (const std::string& name,
                   const Teuchos::RCP<const TimeSeriesReader>& reader,
                   const TimeAxis::Options& time_options,
                   const Teuchos::RCP<const FieldRemapper>& remapper);

  const std::string& name () const { return m_name; }
  const TimeAxis& timeAxis () const { return m_axis; }
  int numComponents () const { return m_num_components; }

  Teuchos::RCP<const Thyra_VectorSpace> targetSpace () const { return m_remapper->targetSpace(); }

  // Set values to the field at time t (model time). values must live on targetSpace(),
  // with numComponents() columns. Returns the bracket used (e.g., to warn if t was clamped).
  // Collective on the comm of the spaces.
  TimeAxis::Bracket evaluate (const double t, Thyra_MultiVector& values);

  // Use a new remapper (e.g., after the target mesh changed). The source space can't change.
  void setRemapper (const Teuchos::RCP<const FieldRemapper>& remapper);

  // Number of snapshot remaps done so far (for testing the cache)
  int numRemaps () const { return m_num_remaps; }

private:
  // R(s[k]), from the cache if possible. If s[k] must be remapped, the cache slot
  // holding s[keep] (the other snapshot needed now) is not overwritten.
  const Thyra_MultiVector& remapped (const int k, const int keep);

  void checkRemapper (const Teuchos::RCP<const FieldRemapper>& remapper) const;

  std::string                             m_name;
  Teuchos::RCP<const TimeSeriesReader>    m_reader;
  TimeAxis                                m_axis;
  Teuchos::RCP<const FieldRemapper>       m_remapper;
  int                                     m_num_components;

  // The stored snapshots, on the source space
  std::vector<Teuchos::RCP<Thyra_MultiVector>> m_snapshots;

  // Two remapped snapshots, on the target space (k=-1: empty). When a third one is needed,
  // the least recently used slot is overwritten: m_lru_clock counts the uses of the cache,
  // and each slot records the count at its last use.
  struct CacheSlot {
    int  k        = -1;
    long last_use = 0;
    Teuchos::RCP<Thyra_MultiVector> values;
  };
  std::array<CacheSlot,2> m_cache;
  long m_lru_clock = 0;

  // The number of snapshots remapped so far (see numRemaps)
  int m_num_remaps = 0;
};

} // namespace Albany

#endif // ALBANY_TIME_SERIES_FIELD_HPP
