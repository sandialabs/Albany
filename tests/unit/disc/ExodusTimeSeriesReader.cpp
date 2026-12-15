//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests for ExodusFileNodes and ExodusTimeSeriesReader. Each test writes its own small
// Exodus files (rank 0, with exodus::writeNodalTimeSeries) for a synthetic "mesh" whose node
// GIDs are not contiguous, whose nodes overlap across ranks, and whose file order differs from
// the mesh order:
//  - times, variable names, and scalar and vector values on every mesh node, with scale factors
//  - the mesh check: a different node count, different ids, moved nodes and renumbered nodes
//    are errors (on all ranks); moves within the tolerance are not
//  - missing variables and files are errors on all ranks
//  - on the file's own mesh ('Source Mesh: File'): the values are read on the file's nodes,
//    split over the ranks in contiguous blocks (GID = position in the file), and each triangle
//    of the file is in the geometry of exactly one rank; a file without triangles is an error

#include "Albany_UnitTestSession.hpp"
#include "Albany_CommUtils.hpp"
#include "Albany_ExodusNodalIO.hpp"
#include "Albany_ExodusTimeSeriesReader.hpp"
#include "Albany_ThyraUtils.hpp"

#include <Teuchos_UnitTestHarness.hpp>

#include <Teuchos_CommHelpers.hpp>

#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace Albany;
using coords_view_t = ExodusFileNodes::coords_view_t;

constexpr int num_nodes = 12;
const std::vector<double> times = {2015.0, 2016.0, 2020.0};

// Node i of the mesh: GID 3*i+16 (file id 3*i+17), at (x,y)
GO     gid (const int i) { return 3*i + 16; }
double xc  (const int i) { return 0.5*i; }
double yc  (const int i) { return 1.0 - 0.02*i*i; }

double smb (const double x, const double y, const double t) { return x + 2*y + t; }
double vel (const double x, const double y, const double t, const int c) { return c==0 ? x*t : y - t; }

// The mesh nodes on this rank: a block of nodes, plus the first node of the next block
// (so the map overlaps across ranks, like the owned+shared nodes of an STK mesh)
std::vector<int> local_nodes (const Teuchos_Comm& comm) {
  const int rank = comm.getRank();
  const int size = comm.getSize();
  const int begin = (num_nodes*rank)/size;
  const int end   = (num_nodes*(rank+1))/size;
  std::vector<int> nodes;
  for (int i=begin; i<end; ++i) {
    nodes.push_back(i);
  }
  if (end<num_nodes and end>begin) {
    nodes.push_back(end);
  }
  return nodes;
}

struct Mesh {
  Teuchos::RCP<const Thyra_VectorSpace> vs;
  coords_view_t x, y, z;
  std::vector<int> nodes;
};

Mesh create_mesh (const Teuchos::RCP<const Teuchos_Comm>& comm) {
  Mesh m;
  m.nodes = local_nodes(*comm);
  Teuchos::Array<GO> gids;
  for (int i : m.nodes) {
    gids.push_back(gid(i));
  }
  m.vs = createVectorSpace(comm,gids);

  const int n = m.nodes.size();
  m.x = coords_view_t("x",n,1);
  m.y = coords_view_t("y",n,1);
  auto x_h = Kokkos::create_mirror_view(m.x);
  auto y_h = Kokkos::create_mirror_view(m.y);
  for (int k=0; k<n; ++k) {
    x_h(k,0) = xc(m.nodes[k]);
    y_h(k,0) = yc(m.nodes[k]);
  }
  Kokkos::deep_copy(m.x,x_h);
  Kokkos::deep_copy(m.y,y_h);
  return m;
}

// Write a file on rank 0. The file lists the nodes in reverse order. modify can change the
// ids and coordinates before writing.
using modifier_t = std::function<void(std::vector<int64_t>& ids, std::vector<double>& x, std::vector<double>& y)>;
void write_file (const Teuchos_Comm& comm, const std::string& name, const modifier_t& modify = {})
{
  if (comm.getRank()==0) {
    std::vector<int64_t> ids;
    std::vector<double> x, y;
    for (int i=num_nodes-1; i>=0; --i) {
      ids.push_back(gid(i)+1);
      x.push_back(xc(i));
      y.push_back(yc(i));
    }
    // Values from the unmodified coordinates
    std::vector<std::vector<std::vector<double>>> values(times.size(),std::vector<std::vector<double>>(3));
    for (std::size_t k=0; k<times.size(); ++k) {
      for (std::size_t n=0; n<ids.size(); ++n) {
        values[k][0].push_back(smb(x[n],y[n],times[k]));
        values[k][1].push_back(vel(x[n],y[n],times[k],0));
        values[k][2].push_back(vel(x[n],y[n],times[k],1));
      }
    }
    if (modify) {
      modify(ids,x,y);
    }
    exodus::writeNodalTimeSeries(name,2,ids,x,y,{},times,{"smb","velocity_x","velocity_y"},values);
  }
  comm.barrier();
}

// File names include the number of ranks: the serial and parallel runs of a test may run
// at the same time in the same directory
std::string file_name (const Teuchos_Comm& comm, const std::string& base) {
  return base + "_np" + std::to_string(comm.getSize()) + ".exo";
}

// Whether f throws std::runtime_error with a message containing what
bool throws_with (const std::function<void()>& f, const std::string& what, std::ostream& out) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    const std::string msg = e.what();
    if (msg.find(what)==std::string::npos) {
      out << "  unexpected message (looking for '" << what << "'):\n" << msg << "\n";
      return false;
    }
    return true;
  }
  out << "  no exception (looking for '" << what << "')\n";
  return false;
}

} // anonymous namespace

TEUCHOS_UNIT_TEST (ExodusTimeSeriesReader, Read)
{
  auto comm = getDefaultComm();
  auto mesh = create_mesh(comm);
  write_file(*comm,file_name(*comm,"exo_ts_read"));

  auto nodes = Teuchos::rcp(new ExodusFileNodes(file_name(*comm,"exo_ts_read"),mesh.vs,mesh.x,mesh.y,mesh.z,1e-10,comm));
  TEST_COMPARE_ARRAYS (nodes->fileTimes(),times);
  const std::vector<std::string> vars = {"smb","velocity_x","velocity_y"};
  TEST_COMPARE_ARRAYS (nodes->nodalVariables(),vars);

  // Scalar
  ExodusTimeSeriesReader smb_reader(nodes,"SMB",1);
  TEST_EQUALITY (smb_reader.numComponents(),1);
  TEST_COMPARE_ARRAYS (smb_reader.fileTimes(),times);
  TEST_ASSERT (smb_reader.sourceSpace()==mesh.vs);

  // Vector, scaled
  const std::vector<double> scale = {2.0, -1.0};
  ExodusTimeSeriesReader vel_reader(nodes,"velocity",2,scale);
  const std::vector<std::string> vel_names = {"velocity_x","velocity_y"};
  TEST_COMPARE_ARRAYS (vel_reader.variableNames(),vel_names);

  auto s = Thyra::createMembers(mesh.vs,1);
  auto v = Thyra::createMembers(mesh.vs,2);
  for (std::size_t k=0; k<times.size(); ++k) {
    smb_reader.read(k,*s);
    vel_reader.read(k,*v);
    const auto s_data = getLocalData(*s);
    const auto v_data = getLocalData(*v);
    for (std::size_t n=0; n<mesh.nodes.size(); ++n) {
      const int i = mesh.nodes[n];
      TEST_FLOATING_EQUALITY (s_data[0][n],smb(xc(i),yc(i),times[k]),1e-14);
      for (int c=0; c<2; ++c) {
        // shift away from 0, since the comparison is relative
        TEST_FLOATING_EQUALITY (v_data[c][n]+100,scale[c]*vel(xc(i),yc(i),times[k],c)+100,1e-14);
      }
    }
  }

  // Missing variables, and wrong numbers of components or scale factors
  TEST_ASSERT (throws_with([&]() { ExodusTimeSeriesReader r(nodes,"temperature",1); },"temperature",out));
  TEST_ASSERT (throws_with([&]() { ExodusTimeSeriesReader r(nodes,"velocity",3); },"velocity_z",out));
  TEST_THROW (ExodusTimeSeriesReader(nodes,"velocity",2,{1.0}),std::invalid_argument);
}

TEUCHOS_UNIT_TEST (ExodusTimeSeriesReader, MeshCheck)
{
  auto comm = getDefaultComm();
  auto mesh = create_mesh(comm);
  auto check = [&](const std::string& file) {
    ExodusFileNodes nodes(file,mesh.vs,mesh.x,mesh.y,mesh.z,1e-6,comm);
  };
  const std::string hint = "Source Mesh: File";

  // Different ids, same count (a different node count is checked in the NodeCount test)
  write_file(*comm,file_name(*comm,"exo_ts_ids"),[](std::vector<int64_t>& ids, std::vector<double>&, std::vector<double>&) {
    ids[3] = 100000;
  });
  TEST_ASSERT (throws_with([&]() { check(file_name(*comm,"exo_ts_ids")); },"node ids",out));
  TEST_ASSERT (throws_with([&]() { check(file_name(*comm,"exo_ts_ids")); },hint,out));

  // A node moved by much more than the tolerance (the mesh's diagonal is about 5.6)
  write_file(*comm,file_name(*comm,"exo_ts_moved"),[](std::vector<int64_t>&, std::vector<double>& x, std::vector<double>&) {
    x[5] += 1e-3;
  });
  TEST_ASSERT (throws_with([&]() { check(file_name(*comm,"exo_ts_moved")); },"not at the simulation mesh's",out));

  // A node moved within the tolerance
  write_file(*comm,file_name(*comm,"exo_ts_moved_tiny"),[](std::vector<int64_t>&, std::vector<double>&, std::vector<double>& y) {
    y[5] += 1e-9;
  });
  TEST_NOTHROW (check(file_name(*comm,"exo_ts_moved_tiny")));

  // Same nodes, renumbered: two ids swapped
  write_file(*comm,file_name(*comm,"exo_ts_renumbered"),[](std::vector<int64_t>& ids, std::vector<double>&, std::vector<double>&) {
    std::swap(ids[2],ids[7]);
  });
  TEST_ASSERT (throws_with([&]() { check(file_name(*comm,"exo_ts_renumbered")); },"not at the simulation mesh's",out));

  // A missing file
  TEST_ASSERT (throws_with([&]() { check(file_name(*comm,"exo_ts_does_not_exist")); },"Could not open",out));
}

TEUCHOS_UNIT_TEST (ExodusTimeSeriesReader, NodeCount)
{
  auto comm = getDefaultComm();
  auto mesh = create_mesh(comm);

  // A file with one node more than the mesh (a node not in the mesh, with id 1)
  if (comm->getRank()==0) {
    std::vector<int64_t> ids = {1};
    std::vector<double> x = {-1}, y = {-1};
    for (int i=0; i<num_nodes; ++i) {
      ids.push_back(gid(i)+1);
      x.push_back(xc(i));
      y.push_back(yc(i));
    }
    exodus::writeNodalTimeSeries(file_name(*comm,"exo_ts_count"),2,ids,x,y,{},{0.0},{"smb"},{{std::vector<double>(ids.size(),1.0)}});
  }
  comm->barrier();

  TEST_ASSERT (throws_with([&]() {
      ExodusFileNodes nodes(file_name(*comm,"exo_ts_count"),mesh.vs,mesh.x,mesh.y,mesh.z,1e-6,comm);
    },"number of nodes in the file: 13",out));
}

TEUCHOS_UNIT_TEST (ExodusTimeSeriesReader, FileMesh)
{
  auto comm = getDefaultComm();
  const std::string file = file_name(*comm,"exo_ts_file_mesh");

  // A 4x3 grid of [0,2]x[0,1] in triangles, with the nodes listed in another order than the
  // grid's: position p holds grid node (7*p)%20
  constexpr int nx = 4, ny = 3, nn = (nx+1)*(ny+1);
  auto grid_node = [](const int p) { return (7*p)%nn; };
  auto x_of = [&](const int p) { return 2.0*(grid_node(p)%(nx+1))/nx; };
  auto y_of = [&](const int p) { return 1.0*(grid_node(p)/(nx+1))/ny; };
  std::vector<int64_t> triangles;
  {
    std::vector<int64_t> pos(nn);
    for (int p=0; p<nn; ++p) {
      pos[grid_node(p)] = p;
    }
    for (int j=0; j<ny; ++j) {
      for (int i=0; i<nx; ++i) {
        const auto a = pos[j*(nx+1)+i], b = pos[j*(nx+1)+i+1];
        const auto c = pos[(j+1)*(nx+1)+i+1], d = pos[(j+1)*(nx+1)+i];
        triangles.insert(triangles.end(),{a,b,c, a,c,d});
      }
    }
  }
  const int num_tris = triangles.size()/3;
  if (comm->getRank()==0) {
    std::vector<int64_t> ids;
    std::vector<double> x, y;
    for (int p=0; p<nn; ++p) {
      ids.push_back(1000+3*p);
      x.push_back(x_of(p));
      y.push_back(y_of(p));
    }
    std::vector<std::vector<std::vector<double>>> values(times.size(),std::vector<std::vector<double>>(1));
    for (std::size_t k=0; k<times.size(); ++k) {
      for (int p=0; p<nn; ++p) {
        values[k][0].push_back(smb(x[p],y[p],times[k]));
      }
    }
    exodus::writeNodalTimeSeries(file,2,ids,x,y,{},times,{"smb"},values,triangles);
  }
  comm->barrier();

  auto nodes = Teuchos::rcp(new ExodusFileNodes(file,comm));
  TEST_ASSERT (nodes->onFileMesh());
  TEST_COMPARE_ARRAYS (nodes->fileTimes(),times);

  // The values: all the file's nodes, once, in contiguous blocks
  const auto vs = nodes->valuesSpace();
  TEST_EQUALITY (vs->dim(),nn);
  TEST_ASSERT (isOneToOne(vs));
  const auto gids = getGlobalElements(vs);
  for (int i=1; i<gids.size(); ++i) {
    TEST_EQUALITY (gids[i],gids[i-1]+1);
  }

  // The triangles: each on one rank, with the file's nodes and coordinates
  const auto& geom = nodes->fileMeshGeometry();
  TEST_EQUALITY (geom.dim,2);
  int num_local = geom.elem_gids.size(), num_global = 0;
  Teuchos::reduceAll(*comm,Teuchos::REDUCE_SUM,num_local,Teuchos::outArg(num_global));
  TEST_EQUALITY (num_global,num_tris);
  for (std::size_t ie=0; ie<geom.elem_gids.size(); ++ie) {
    const auto e = geom.elem_gids[ie];
    for (int v=0; v<3; ++v) {
      const int lv = geom.elem_verts[3*ie+v];
      const auto p = geom.vert_gids[lv];
      TEST_EQUALITY (p,triangles[3*e+v]);
      TEST_EQUALITY (geom.coords[2*lv],x_of(p));
      TEST_EQUALITY (geom.coords[2*lv+1],y_of(p));
    }
  }

  // The values read, on the file's nodes
  ExodusTimeSeriesReader reader(nodes,"smb",1);
  TEST_ASSERT (reader.sourceSpace()==vs);
  auto values = Thyra::createMembers(vs,1);
  for (std::size_t k=0; k<times.size(); ++k) {
    reader.read(k,*values);
    const auto data = getLocalData(*values);
    for (int i=0; i<gids.size(); ++i) {
      TEST_FLOATING_EQUALITY (data[0][i],smb(x_of(gids[i]),y_of(gids[i]),times[k]),1e-14);
    }
  }

  // On the simulation mesh there is no file mesh
  auto mesh = create_mesh(comm);
  write_file(*comm,file_name(*comm,"exo_ts_same_mesh"));
  ExodusFileNodes same_nodes(file_name(*comm,"exo_ts_same_mesh"),mesh.vs,mesh.x,mesh.y,mesh.z,1e-6,comm);
  TEST_ASSERT (not same_nodes.onFileMesh());
  TEST_THROW (same_nodes.fileMeshGeometry(),std::logic_error);

  // A file without triangles, and a missing file, are errors on all ranks
  TEST_ASSERT (throws_with([&]() { ExodusFileNodes n(file_name(*comm,"exo_ts_same_mesh"),comm); },"no elements",out));
  TEST_ASSERT (throws_with([&]() { ExodusFileNodes n(file_name(*comm,"exo_ts_does_not_exist"),comm); },"Could not open",out));
}
