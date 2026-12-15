//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

#include "Albany_ExodusTimeSeriesReader.hpp"

#include "Albany_CommUtils.hpp"
#include "Albany_ExodusNodalIO.hpp"
#include "Albany_ExodusRemapGeometry.hpp"
#include "Albany_Gather.hpp"
#include "Albany_ThyraUtils.hpp"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_TestForException.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace Albany {

namespace {

void broadcastString (const Teuchos_Comm& comm, std::string& s)
{
  int size = s.size();
  Teuchos::broadcast(comm,0,&size);
  s.resize(size);
  if (size>0) {
    Teuchos::broadcast(comm,0,size,&s[0]);
  }
}

void broadcastDoubles (const Teuchos_Comm& comm, std::vector<double>& v)
{
  int size = v.size();
  Teuchos::broadcast(comm,0,&size);
  v.resize(size);
  if (size>0) {
    Teuchos::broadcast(comm,0,size,v.data());
  }
}

void broadcastStrings (const Teuchos_Comm& comm, std::vector<std::string>& v)
{
  // Join the names with newlines. A name with a newline would be split: check the count.
  int count = v.size();
  Teuchos::broadcast(comm,0,&count);
  std::string all;
  for (const auto& s : v) {
    all += s + "\n";
  }
  broadcastString(comm,all);
  v.clear();
  std::istringstream ss(all);
  for (std::string s; std::getline(ss,s);) {
    v.push_back(s);
  }
  // All ranks split the same string, so they all throw together
  TEUCHOS_TEST_FOR_EXCEPTION (static_cast<int>(v.size())!=count, std::runtime_error,
      "Error! A variable name in an Exodus file contains a newline (" << count << " names were read,\n"
      "  but they make " << v.size() << " lines).\n");
}

// Run f on rank 0. If it throws there, throw on every rank, with the same message,
// so that the ranks don't hang waiting for each other.
void onRoot (const Teuchos_Comm& comm, const std::function<void()>& f)
{
  int failed = 0;
  std::string msg;
  if (comm.getRank()==0) {
    try {
      f();
    } catch (const std::exception& e) {
      failed = 1;
      msg = e.what();
    }
  }
  Teuchos::broadcast(comm,0,&failed);
  if (failed) {
    broadcastString(comm,msg);
    throw std::runtime_error(msg);
  }
}

std::string remapHint () {
  return "  With 'Source Mesh: Same' (the default), the file must be on the simulation mesh (same nodes, ids\n"
         "  and coordinates). To remap the fields from the file's own mesh (triangles) instead, set\n"
         "  'Source Mesh: File' in the 'Time Series' sublist.\n";
}

} // anonymous namespace

ExodusFileNodes::
ExodusFileNodes (const std::string& file_name,
                 const Teuchos::RCP<const Thyra_VectorSpace>& mesh_vs,
                 const coords_view_t& x,
                 const coords_view_t& y,
                 const coords_view_t& z,
                 const double rel_tol,
                 const Teuchos::RCP<const Teuchos_Comm>& comm)
 : m_file_name (file_name)
 , m_comm (comm)
{
  TEUCHOS_TEST_FOR_EXCEPTION (mesh_vs.is_null() or comm.is_null(), std::invalid_argument,
      "Error! ExodusFileNodes needs a valid mesh vector space and comm.\n");
  TEUCHOS_TEST_FOR_EXCEPTION (not (rel_tol>=0), std::invalid_argument,
      "Error! Invalid tolerance (" << rel_tol << ") for the mesh check of file '" << file_name << "'.\n");

  // Rank 0 reads the file's nodes, times and variable names
  exodus::NodalFileInfo info;
  onRoot(*comm,[&]() {
    info = exodus::readNodalFileInfo(file_name,true);
  });
  int num_dim = info.num_dim;
  Teuchos::broadcast(*comm,0,&num_dim);
  m_times = info.times;
  m_nodal_vars = info.nodal_vars;
  broadcastDoubles(*comm,m_times);
  broadcastStrings(*comm,m_nodal_vars);

  // Check 1: the file and the mesh have the same node ids (file id = mesh GID + 1)
  const auto mesh_gids = getGlobalElements(mesh_vs);
  Teuchos::Array<GO> all_mesh_gids;
  gatherV(comm,mesh_gids(),all_mesh_gids,0);
  onRoot(*comm,[&]() {
    std::sort(all_mesh_gids.begin(),all_mesh_gids.end());
    all_mesh_gids.erase(std::unique(all_mesh_gids.begin(),all_mesh_gids.end()),all_mesh_gids.end());

    std::vector<GO> file_gids(info.node_ids.begin(),info.node_ids.end());
    for (auto& gid : file_gids) {
      gid -= 1;
    }
    std::sort(file_gids.begin(),file_gids.end());
    if (std::adjacent_find(file_gids.begin(),file_gids.end())!=file_gids.end()) {
      throw std::runtime_error("Error! The Exodus file '" + file_name + "' has repeated node ids.\n");
    }

    std::ostringstream msg;
    if (static_cast<std::size_t>(all_mesh_gids.size())!=file_gids.size()) {
      msg << "Error! The Exodus file '" << file_name << "' is not on the simulation mesh.\n"
          << "  - number of nodes in the file: " << file_gids.size() << "\n"
          << "  - number of nodes in the mesh: " << all_mesh_gids.size() << "\n"
          << remapHint();
      throw std::runtime_error(msg.str());
    }
    for (std::size_t i=0; i<file_gids.size(); ++i) {
      if (file_gids[i]!=all_mesh_gids[i]) {
        msg << "Error! The node ids of the Exodus file '" << file_name << "' differ from the simulation mesh's.\n"
            << "  - first difference (ids sorted): file id " << file_gids[i]+1
            << ", mesh id " << all_mesh_gids[i]+1 << "\n"
            << remapHint();
        throw std::runtime_error(msg.str());
      }
    }
  });

  // The file's nodes on rank 0, in file order, and the transfer to the mesh nodes
  Teuchos::Array<GO> file_order_gids(info.node_ids.size());
  for (std::size_t i=0; i<info.node_ids.size(); ++i) {
    file_order_gids[i] = info.node_ids[i] - 1;
  }
  Teuchos::RCP<const Thyra_VectorSpace> file_vs = createVectorSpace(comm,file_order_gids);
  m_cas = createCombineAndScatterManager(file_vs,mesh_vs);

  // Check 2: same coordinates for the same id. Compare the dimensions both have.
  auto x_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),x);
  auto y_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),y);
  auto z_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),z);
  const std::vector<decltype(x_h)> mesh_coords = {x_h,y_h,z_h};
  const int num_local = getLocalSubdim(mesh_vs);
  int ndim = 0;
  while (ndim<std::min(num_dim,3) and mesh_coords[ndim].extent_int(0)==num_local and
         (num_local==0 or mesh_coords[ndim].data()!=nullptr)) {
    ++ndim;
  }
  // All ranks must agree on ndim (a rank with no nodes may see empty views)
  int ndim_global = ndim;
  Teuchos::reduceAll(*comm,Teuchos::REDUCE_MIN,ndim,Teuchos::outArg(ndim_global));
  ndim = ndim_global;
  if (ndim==0) {
    return;
  }

  auto file_coords = Thyra::createMembers(file_vs,ndim);
  if (comm->getRank()==0) {
    auto data = getNonconstLocalData(*file_coords);
    const std::vector<const std::vector<double>*> file_xyz = {&info.x,&info.y,&info.z};
    for (int d=0; d<ndim; ++d) {
      for (std::size_t i=0; i<file_xyz[d]->size(); ++i) {
        data[d][i] = (*file_xyz[d])[i];
      }
    }
  }
  auto file_coords_on_mesh = Thyra::createMembers(mesh_vs,ndim);
  scatter(*file_coords,*file_coords_on_mesh);
  const auto fc = getLocalData(*file_coords_on_mesh);

  std::vector<double> local_min(ndim, std::numeric_limits<double>::max());
  std::vector<double> local_max(ndim,-std::numeric_limits<double>::max());
  double local_dev = 0;
  for (int d=0; d<ndim; ++d) {
    for (int i=0; i<num_local; ++i) {
      const double c = mesh_coords[d](i,0);
      local_min[d] = std::min(local_min[d],c);
      local_max[d] = std::max(local_max[d],c);
      local_dev = std::max(local_dev,std::abs(fc[d][i]-c));
    }
  }
  std::vector<double> global_min(ndim), global_max(ndim);
  double max_dev = 0;
  Teuchos::reduceAll(*comm,Teuchos::REDUCE_MIN,ndim,local_min.data(),global_min.data());
  Teuchos::reduceAll(*comm,Teuchos::REDUCE_MAX,ndim,local_max.data(),global_max.data());
  Teuchos::reduceAll(*comm,Teuchos::REDUCE_MAX,local_dev,Teuchos::outArg(max_dev));

  double diag2 = 0;
  for (int d=0; d<ndim; ++d) {
    diag2 += std::pow(global_max[d]-global_min[d],2);
  }
  const double diag = diag2>0 ? std::sqrt(diag2) : 1.0;
  const double tol = rel_tol*diag;
  TEUCHOS_TEST_FOR_EXCEPTION (not (max_dev<=tol), std::runtime_error,
      "Error! The nodes of the Exodus file '" << file_name << "' are not at the simulation mesh's\n"
      "  node positions (nodes matched by id): the file was written on another mesh, or with another\n"
      "  node numbering.\n"
      "  - largest distance along a coordinate: " << max_dev << "\n"
      "  - tolerance: " << tol << " (" << rel_tol << " times the mesh's bounding-box diagonal, " << diag << ")\n"
      << remapHint());
}

ExodusFileNodes::
ExodusFileNodes (const std::string& file_name,
                 const Teuchos::RCP<const Teuchos_Comm>& comm)
 : m_file_name (file_name)
 , m_comm (comm)
 , m_on_file_mesh (true)
{
  TEUCHOS_TEST_FOR_EXCEPTION (comm.is_null(), std::invalid_argument,
      "Error! ExodusFileNodes needs a valid comm.\n");

  // Rank 0 reads the number of nodes, the times and the variable names
  exodus::NodalFileInfo info;
  onRoot(*comm,[&]() {
    info = exodus::readNodalFileInfo(file_name,false);
  });
  GO num_nodes = info.numNodes();
  Teuchos::broadcast(*comm,0,&num_nodes);
  m_times = info.times;
  m_nodal_vars = info.nodal_vars;
  broadcastDoubles(*comm,m_times);
  broadcastStrings(*comm,m_nodal_vars);

  // The triangles, for the remap (this also checks that the file has a mesh of triangles)
  m_geometry = exodusRemapSource(file_name,getMpiCommFromTeuchosComm(comm));

  // The file's nodes on rank 0, in file order, and split in contiguous blocks over the ranks
  const GO rank = comm->getRank();
  const GO size = comm->getSize();
  Teuchos::Array<GO> file_gids, block_gids;
  if (rank==0) {
    for (GO i=0; i<num_nodes; ++i) {
      file_gids.push_back(i);
    }
  }
  for (GO i=(num_nodes*rank)/size; i<(num_nodes*(rank+1))/size; ++i) {
    block_gids.push_back(i);
  }
  Teuchos::RCP<const Thyra_VectorSpace> file_vs = createVectorSpace(comm,file_gids);
  Teuchos::RCP<const Thyra_VectorSpace> block_vs = createVectorSpace(comm,block_gids);
  m_cas = createCombineAndScatterManager(file_vs,block_vs);
}

const remap::SimplexMeshGeometry& ExodusFileNodes::
fileMeshGeometry () const
{
  TEUCHOS_TEST_FOR_EXCEPTION (not m_on_file_mesh, std::logic_error,
      "Error! The values of the Exodus file '" << m_file_name << "' are read on the simulation mesh:\n"
      "  there is no file mesh.\n");
  return m_geometry;
}

void ExodusFileNodes::
scatter (const Thyra_MultiVector& file_values, Thyra_MultiVector& mesh_values) const
{
  m_cas->scatter(file_values,mesh_values,CombineMode::INSERT);
}

ExodusTimeSeriesReader::
ExodusTimeSeriesReader (const Teuchos::RCP<const ExodusFileNodes>& nodes,
                        const std::string& field_name,
                        const int num_components,
                        const std::vector<double>& scale_factors)
 : m_nodes (nodes)
 , m_scale_factors (scale_factors)
{
  TEUCHOS_TEST_FOR_EXCEPTION (nodes.is_null(), std::invalid_argument,
      "Error! ExodusTimeSeriesReader needs valid file nodes.\n");

  // All ranks have the variable names, so all ranks throw together if some are missing
  try {
    m_var_names = exodus::nodalComponentNames(nodes->nodalVariables(),field_name,num_components);
  } catch (const std::exception& e) {
    TEUCHOS_TEST_FOR_EXCEPTION (true, std::runtime_error,
        e.what() << "  - file: " << nodes->fileName() << "\n");
  }

  if (m_scale_factors.empty()) {
    m_scale_factors.resize(num_components,1.0);
  }
  TEUCHOS_TEST_FOR_EXCEPTION (static_cast<int>(m_scale_factors.size())!=num_components, std::invalid_argument,
      "Error! Field '" << field_name << "' has " << num_components << " components, but "
      << m_scale_factors.size() << " scale factors were given.\n");
  TEUCHOS_TEST_FOR_EXCEPTION (nodes->fileTimes().empty(), std::runtime_error,
      "Error! The Exodus file '" << nodes->fileName() << "' has no time steps.\n");
}

void ExodusTimeSeriesReader::
read (const int step, Thyra_MultiVector& values) const
{
  const int ncomp = numComponents();
  TEUCHOS_TEST_FOR_EXCEPTION (values.domain()->dim()!=ncomp, std::invalid_argument,
      "Error! Wrong number of columns for the values of variable(s) read from '" << m_nodes->fileName() << "'.\n");

  auto file_values = Thyra::createMembers(m_nodes->fileSpace(),ncomp);
  onRoot(*m_nodes->comm(),[&]() {
    const auto v = exodus::readNodalVariables(m_nodes->fileName(),step,m_var_names);
    auto data = getNonconstLocalData(*file_values);
    for (int c=0; c<ncomp; ++c) {
      for (std::size_t i=0; i<v[c].size(); ++i) {
        data[c][i] = m_scale_factors[c]*v[c][i];
      }
    }
  });
  m_nodes->scatter(*file_values,values);
}

} // namespace Albany
