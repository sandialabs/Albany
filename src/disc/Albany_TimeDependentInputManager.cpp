//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_TimeDependentInputManager.hpp"

#include "Albany_DiscretizationUtils.hpp"

#include <Teuchos_oblackholestream.hpp>
#include <Teuchos_ParameterListExceptions.hpp>
#include <Teuchos_TestForException.hpp>

#include <stdexcept>

namespace Albany {

namespace {

std::string fieldKey (const int ifield) {
  return "Field " + std::to_string(ifield);
}

// The state name of a 'Required Fields Info' entry (same rule as loadRequiredInputFields)
std::string stateName (const Teuchos::ParameterList& fparams) {
  return fparams.isParameter("State Name") ? fparams.get<std::string>("State Name")
                                           : fparams.get<std::string>("Field Name");
}

std::string getOr (const Teuchos::ParameterList& pl, const std::string& name, const std::string& def) {
  return pl.isParameter(name) ? pl.get<std::string>(name) : def;
}

int numFields (const Teuchos::ParameterList& req_fields_info) {
  return req_fields_info.isParameter("Number Of Fields") ? req_fields_info.get<int>("Number Of Fields") : 0;
}

// The sublist of a field: each of the 'Number Of Fields' fields must have one
const Teuchos::ParameterList& fieldParams (const Teuchos::ParameterList& req_fields_info, const int ifield) {
  TEUCHOS_TEST_FOR_EXCEPTION (not req_fields_info.isSublist(fieldKey(ifield)), Teuchos::Exceptions::InvalidParameter,
      "Error! '" << req_fields_info.name() << "' has 'Number Of Fields: " << numFields(req_fields_info) << "',\n"
      "  but no sublist '" << fieldKey(ifield) << "'.\n");
  return req_fields_info.sublist(fieldKey(ifield));
}

} // anonymous namespace

TimeDependentInputManager::
TimeDependentInputManager (const MeshAccess& mesh_access)
 : m_mesh_access (mesh_access)
{
  TEUCHOS_TEST_FOR_EXCEPTION (not m_mesh_access.get_nodes or not m_mesh_access.store_nodal_field,
      std::invalid_argument,
      "Error! TimeDependentInputManager needs a complete MeshAccess.\n");

  m_quiet_out = Teuchos::fancyOStream(Teuchos::rcp(new Teuchos::oblackholestream()));
}

bool TimeDependentInputManager::
isTimeDependent (const Teuchos::ParameterList& fparams)
{
  // Only an explicit request makes a field time dependent: a 't' in the expression is not
  // enough (it may be a parameter, e.g. ['t=10', 't*x'])
  if (not fparams.isParameter("Time Dependent") or not fparams.get<bool>("Time Dependent")) {
    return false;
  }

  const std::string name   = stateName(fparams);
  const std::string usage  = getOr(fparams,"Field Usage","Input");
  const std::string origin = getOr(fparams,"Field Origin","INVALID");
  const bool is_input = usage=="Input" or usage=="Input-Output";
  const bool has_expr = fparams.isParameter("Field Expression");
  TEUCHOS_TEST_FOR_EXCEPTION (not (is_input and origin=="File" and has_expr),
      Teuchos::Exceptions::InvalidParameter,
      "Error! Field '" << name << "' has 'Time Dependent: true', but only input fields\n"
      "  ('Field Usage' Input or Input-Output) with 'Field Origin: File' and a 'Field Expression'\n"
      "  can be time dependent (for now).\n");
  TEUCHOS_TEST_FOR_EXCEPTION (fparams.isParameter("File Name") or fparams.isParameter("Field Value") or
                              fparams.isParameter("Random Value"),
      Teuchos::Exceptions::InvalidParameter,
      "Error! Field '" << name << "' is time dependent: it cannot also have a 'File Name',\n"
      "  'Field Value' or 'Random Value'.\n");
  return true;
}

bool TimeDependentInputManager::
hasTimeDependentFields (const Teuchos::ParameterList& req_fields_info)
{
  // Check every field (don't stop at the first time-dependent one): each must have its
  // sublist, and a field that asks to be time dependent but can't is an error
  const int num_fields = numFields(req_fields_info);
  bool any = false;
  for (int ifield=0; ifield<num_fields; ++ifield) {
    any = isTimeDependent(fieldParams(req_fields_info,ifield)) or any;
  }
  return any;
}

void TimeDependentInputManager::
addFields (const Teuchos::ParameterList& req_fields_info)
{
  const int num_fields = numFields(req_fields_info);
  for (int ifield=0; ifield<num_fields; ++ifield) {
    const auto& fparams = fieldParams(req_fields_info,ifield);
    if (not isTimeDependent(fparams)) {
      continue;
    }

    ExprField f;
    f.name   = stateName(fparams);
    f.params = fparams;

    // The static load (loadRequiredInputFields) skips these fields, and the expressions are
    // checked at the first update. Only nodal, non-layered fields can be computed from an
    // expression.
    const std::string ftype = getOr(fparams,"Field Type","INVALID");
    TEUCHOS_TEST_FOR_EXCEPTION (ftype!="Node Scalar" and ftype!="Node Vector",
        Teuchos::Exceptions::InvalidParameterValue,
        "Error! Time-dependent field '" << f.name << "' has type '" << ftype << "'.\n"
        "  Only 'Node Scalar' and 'Node Vector' fields can be computed from a time-dependent expression.\n");
    f.scalar = ftype=="Node Scalar";

    bool replaced = false;
    for (auto& existing : m_fields) {
      if (existing.name==f.name) {
        existing = f;
        replaced = true;
      }
    }
    if (not replaced) {
      m_fields.push_back(f);
    }
  }
}

bool TimeDependentInputManager::
hasField (const std::string& name) const
{
  for (const auto& f : m_fields) {
    if (f.name==name) {
      return true;
    }
  }
  return false;
}

std::vector<std::string> TimeDependentInputManager::
names () const
{
  std::vector<std::string> n;
  for (const auto& f : m_fields) {
    n.push_back(f.name);
  }
  return n;
}

std::set<std::string> TimeDependentInputManager::
update (const double t)
{
  std::set<std::string> changed;
  if (m_fields.empty()) {
    return changed;
  }

  // Get the nodes once for all fields (the coordinates may have changed since the last update)
  coords_view_t x, y, z;
  const auto nodes_vs = m_mesh_access.get_nodes(x,y,z);

  for (const auto& f : m_fields) {
    const auto values = computeField(f.name, f.params, x, y, z, nodes_vs,
                                     /* nodal = */ true, f.scalar, /* layered = */ false,
                                     m_quiet_out, t);
    m_mesh_access.store_nodal_field(f.name,values.getConst());
    changed.insert(f.name);
  }
  return changed;
}

} // namespace Albany
