//*****************************************************************//
//    Albany 3.0:  Copyright 2016 Sandia Corporation               //
//    This Software is released under the BSD license detailed     //
//    in the file "license.txt" in the top-level Albany directory  //
//*****************************************************************//

// Unit tests of RemapBuilder (P1 interpolation weights between distributed simplex meshes) and
// CrsFieldRemapper, on a structured triangle mesh of the unit square (and a 1d mesh):
//  - the element chosen for each point, and its status, match a brute-force reference, for
//    three partitions of the source elements and of the query points (so the weights don't
//    depend on the number of ranks or the partition): the element with the smallest id among
//    those containing the point (points on shared edges and vertices), else the closest one
//  - the weights are in [0,1] and sum to 1; they are the barycentric coordinates of the
//    closest point of the chosen element, and reproduce linear fields there
//  - Inside, Near (roundoff off the boundary) and Outside points; 'Outside Policy: Error'
//    throws on all ranks; invalid input on one rank throws on all ranks
//  - CrsFieldRemapper applies the weights to multivectors (one column per component), with
//    the source values owned by other ranks than the points

#include "Albany_CommUtils.hpp"
#include "Albany_CrsFieldRemapper.hpp"
#include "Albany_RemapBuilder.hpp"
#include "Albany_ThyraUtils.hpp"

#include <Teuchos_LocalTestingHelpers.hpp>
#include <Teuchos_UnitTestHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace Albany::remap;

constexpr gid_type elem_gid_offset = 1000;  // element ids need not start at 0
constexpr gid_type point_gid_offset = 5000;

// An n x n structured mesh of [0,1]^2, two triangles per square, diagonals alternating
struct GlobalMesh {
  int n;
  std::vector<double> X;   // 2 per vertex; the vertex gid is its index
  std::vector<int> T;      // 3 per triangle; the element gid is elem_gid_offset + its index
  int nelems () const { return T.size()/3; }
  int nverts () const { return X.size()/2; }
};

GlobalMesh makeMesh (const int n)
{
  GlobalMesh m;
  m.n = n;
  for (int j=0; j<=n; ++j) {
    for (int i=0; i<=n; ++i) {
      m.X.push_back(double(i)/n);
      m.X.push_back(double(j)/n);
    }
  }
  auto id = [&](int i, int j) { return j*(n+1) + i; };
  for (int j=0; j<n; ++j) {
    for (int i=0; i<n; ++i) {
      const int a = id(i,j), b = id(i+1,j), c = id(i+1,j+1), d = id(i,j+1);
      if ((i+j)%2==0) {
        m.T.insert(m.T.end(),{a,b,c,a,c,d});
      } else {
        m.T.insert(m.T.end(),{a,b,d,b,c,d});
      }
    }
  }
  return m;
}

// The owner of element e in partition 'seed' (scattered, unlike a block partition)
int elemOwner (const int e, const int seed, const int size)
{
  return static_cast<int>((static_cast<unsigned long long>(e)*2654435761ULL + seed*97) % 1000003) % size;
}

// The owner of vertex v: the smallest owner of its elements
std::vector<int> vertOwners (const GlobalMesh& m, const int seed, const int size)
{
  std::vector<int> owner(m.nverts(),size);
  for (int e=0; e<m.nelems(); ++e) {
    for (int v=0; v<3; ++v) {
      auto& o = owner[m.T[3*e+v]];
      o = std::min(o,elemOwner(e,seed,size));
    }
  }
  return owner;
}

SimplexMeshGeometry localGeometry (const GlobalMesh& m, const int rank, const int size, const int seed)
{
  SimplexMeshGeometry g;
  g.dim = 2;
  std::map<int,int> lid;
  std::vector<int> elems;
  for (int e=0; e<m.nelems(); ++e) {
    if (elemOwner(e,seed,size)==rank) {
      elems.push_back(e);
    }
  }
  if (seed%2==1) {
    std::reverse(elems.begin(),elems.end());   // the local order must not matter either
  }
  for (const int e : elems) {
    g.elem_gids.push_back(elem_gid_offset + e);
    for (int v=0; v<3; ++v) {
      const int gv = m.T[3*e+v];
      auto it = lid.find(gv);
      if (it==lid.end()) {
        it = lid.emplace(gv,static_cast<int>(g.vert_gids.size())).first;
        g.vert_gids.push_back(gv);
        g.coords.push_back(m.X[2*gv]);
        g.coords.push_back(m.X[2*gv+1]);
      }
      g.elem_verts.push_back(it->second);
    }
  }
  return g;
}

// Query points: random, the vertices, the edge midpoints, and points off the boundary
std::vector<double> queryPoints (const GlobalMesh& m)
{
  std::vector<double> P;
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> U(0,1);
  for (int k=0; k<200; ++k) {
    P.push_back(U(gen));
    P.push_back(U(gen));
  }
  P.insert(P.end(),m.X.begin(),m.X.end());
  for (int e=0; e<m.nelems(); ++e) {
    for (int k=0; k<3; ++k) {
      const int a = m.T[3*e+k], b = m.T[3*e+(k+1)%3];
      P.push_back(0.5*(m.X[2*a]+m.X[2*b]));
      P.push_back(0.5*(m.X[2*a+1]+m.X[2*b+1]));
    }
  }
  P.insert(P.end(),{0.3,-1e-13,  1+1e-12,0.7});   // roundoff: Inside
  P.insert(P.end(),{0.45,-1e-6,  -2e-6,0.25});    // Near (within 1e-4 element sizes)
  P.insert(P.end(),{0.5,1.3,  -0.7,-0.2,  6.0,0.5}); // Outside
  return P;
}

// Brute force: the expected element and status of a point
void reference (const GlobalMesh& m, const double x, const double y, const RemapOptions& o,
                gid_type& elem, PointStatus& status)
{
  gid_type inside = -1, closest = -1;
  double d_closest = 0, h_closest = 0;
  for (int e=0; e<m.nelems(); ++e) {
    double A[3][2];
    for (int v=0; v<3; ++v) {
      A[v][0] = m.X[2*m.T[3*e+v]];
      A[v][1] = m.X[2*m.T[3*e+v]+1];
    }
    double h = 0;
    for (int i=0; i<3; ++i) {
      for (int j=i+1; j<3; ++j) {
        h = std::max(h,std::hypot(A[i][0]-A[j][0],A[i][1]-A[j][1]));
      }
    }
    const double det = (A[1][0]-A[0][0])*(A[2][1]-A[0][1]) - (A[2][0]-A[0][0])*(A[1][1]-A[0][1]);
    const double l1 = ((x-A[0][0])*(A[2][1]-A[0][1]) - (A[2][0]-A[0][0])*(y-A[0][1]))/det;
    const double l2 = ((A[1][0]-A[0][0])*(y-A[0][1]) - (x-A[0][0])*(A[1][1]-A[0][1]))/det;
    double d = 0;
    if (l1<0 or l2<0 or 1-l1-l2<0) {
      d = 1e300;
      for (int i=0; i<3; ++i) {
        const int j = (i+1)%3;
        const double ex = A[j][0]-A[i][0], ey = A[j][1]-A[i][1];
        double t = ((x-A[i][0])*ex + (y-A[i][1])*ey)/(ex*ex+ey*ey);
        t = std::min(1.0,std::max(0.0,t));
        d = std::min(d,std::hypot(x-A[i][0]-t*ex,y-A[i][1]-t*ey));
      }
    }
    const gid_type gid = elem_gid_offset + e;
    if (d<=o.search_tolerance*h) {
      if (inside<0 or gid<inside) {
        inside = gid;
      }
    } else if (closest<0 or d<d_closest or (d==d_closest and gid<closest)) {
      closest = gid;
      d_closest = d;
      h_closest = h;
    }
  }
  if (inside>=0) {
    elem = inside;
    status = PointStatus::Inside;
  } else {
    elem = closest;
    status = d_closest<=o.near_tolerance*h_closest ? PointStatus::Near : PointStatus::Outside;
  }
}

double f0 (const double x, const double y) { return 1 + 2*x - 3*y; }
double f1 (const double x, const double y) { return -x + 5*y; }

} // anonymous namespace

TEUCHOS_UNIT_TEST (RemapBuilder, Triangles)
{
  using namespace Albany;

  auto comm = getDefaultComm();
  const MPI_Comm mpi_comm = getMpiCommFromTeuchosComm(comm);
  const int rank = comm->getRank();
  const int size = comm->getSize();

  const auto m = makeMesh(8);
  const auto P = queryPoints(m);
  const int npts = P.size()/2;

  remap::RemapOptions opts;
  for (const int seed : {0,1,2}) {
    out << " -> partition " << seed << "\n";
    const auto source = localGeometry(m,rank,size,seed);
    remap::QueryPoints q;
    q.dim = 2;
    std::vector<int> mine;
    for (int i=0; i<npts; ++i) {
      if ((i+seed)%size==rank) {
        mine.push_back(i);
        q.coords.push_back(P[2*i]);
        q.coords.push_back(P[2*i+1]);
        q.gids.push_back(point_gid_offset + i);
      }
    }

    const auto w = remap::buildP1Weights(source,q,opts,mpi_comm);
    TEST_EQUALITY (w.num_cols_per_row,3);
    TEST_EQUALITY (w.row_gids.size(),mine.size());

    for (std::size_t r=0; r<mine.size(); ++r) {
      const double x = P[2*mine[r]], y = P[2*mine[r]+1];
      remap::gid_type elem;
      remap::PointStatus status;
      reference(m,x,y,opts,elem,status);
      TEST_EQUALITY (w.row_gids[r],q.gids[r]);
      TEST_EQUALITY (w.source_elem[r],elem);
      TEST_EQUALITY (static_cast<int>(w.status[r]),static_cast<int>(status));

      // Weights of the closest point (cx,cy) of the element: in [0,1], sum 1
      double sum = 0, cx = 0, cy = 0, fw = 0;
      for (int v=0; v<3; ++v) {
        const double wv = w.vals[3*r+v];
        const auto gv = w.col_gids[3*r+v];
        TEST_ASSERT (wv>=0 and wv<=1);
        sum += wv;
        cx += wv*m.X[2*gv];
        cy += wv*m.X[2*gv+1];
        fw += wv*f0(m.X[2*gv],m.X[2*gv+1]);
      }
      TEST_FLOATING_EQUALITY (sum,1.0,1e-14);
      TEST_ASSERT (std::fabs(std::hypot(x-cx,y-cy)-w.distance[r])<1e-12);
      TEST_ASSERT (std::fabs(fw-f0(cx,cy))<1e-12);
      if (status==remap::PointStatus::Inside) {
        // Linear fields are reproduced (the point is at most the tolerance away)
        TEST_ASSERT (std::fabs(fw-f0(x,y))<1e-12 + 4*w.distance[r]);
      }
    }

    const auto counts = remap::countStatus(w,mpi_comm);
    TEST_EQUALITY (counts.inside + counts.near + counts.outside, npts);
    TEST_EQUALITY (counts.near, 2);
    TEST_EQUALITY (counts.outside, 3);

    // CrsFieldRemapper: two linear fields, from the owned source vertices to the points
    const auto vowner = vertOwners(m,seed,size);
    Teuchos::Array<GO> src_gids, tgt_gids;
    for (int v=0; v<m.nverts(); ++v) {
      if (vowner[v]==rank) {
        src_gids.push_back(v);
      }
    }
    for (const auto g : q.gids) {
      tgt_gids.push_back(g);
    }
    Teuchos::RCP<const Thyra_VectorSpace> src_vs = createVectorSpace(comm,src_gids());
    Teuchos::RCP<const Thyra_VectorSpace> tgt_vs = createVectorSpace(comm,tgt_gids());
    CrsFieldRemapper remapper(src_vs,tgt_vs,w.num_cols_per_row,w.row_gids,w.col_gids,w.vals);
    TEST_ASSERT (Teuchos::nonnull(remapper.linearOp()));

    auto src = Thyra::createMembers(src_vs,2);
    auto dst = Thyra::createMembers(tgt_vs,2);
    {
      auto s = getNonconstLocalData(*src);
      for (int i=0; i<src_gids.size(); ++i) {
        const double x = m.X[2*src_gids[i]], y = m.X[2*src_gids[i]+1];
        s[0][i] = f0(x,y);
        s[1][i] = f1(x,y);
      }
    }
    remapper.remap(*src,*dst);
    const auto d = getLocalData(*dst);
    for (std::size_t r=0; r<mine.size(); ++r) {
      double cx = 0, cy = 0;
      for (int v=0; v<3; ++v) {
        cx += w.vals[3*r+v]*m.X[2*w.col_gids[3*r+v]];
        cy += w.vals[3*r+v]*m.X[2*w.col_gids[3*r+v]+1];
      }
      TEST_ASSERT (std::fabs(d[0][r]-f0(cx,cy))<1e-12);
      TEST_ASSERT (std::fabs(d[1][r]-f1(cx,cy))<1e-12);
    }

    // The rows must be the owned entries of the target space
    if (seed==0) {
      Teuchos::Array<GO> other_gids;
      for (const auto g : q.gids) {
        other_gids.push_back(g+1000000);
      }
      Teuchos::RCP<const Thyra_VectorSpace> other_vs = createVectorSpace(comm,other_gids());
      TEST_THROW (CrsFieldRemapper(src_vs,other_vs,3,w.row_gids,w.col_gids,w.vals),
                  std::invalid_argument);
    }
  }

  // 'Outside Policy: Error': a point far outside, on the last rank only, throws on all ranks
  {
    const auto source = localGeometry(m,rank,size,0);
    remap::QueryPoints q;
    q.dim = 2;
    if (rank==size-1) {
      q.coords = {0.5,0.5, 3.0,3.0};
      q.gids = {1,2};
    }
    remap::RemapOptions err_opts;
    err_opts.outside_policy = remap::OutsidePolicy::Error;
    TEST_THROW (remap::buildP1Weights(source,q,err_opts,mpi_comm),std::runtime_error);
  }

  // Invalid input on rank 0 only: all ranks throw
  {
    auto source = localGeometry(m,rank,size,0);
    if (rank==0 and not source.elem_verts.empty()) {
      source.elem_verts[0] = -5;
    }
    remap::QueryPoints q;
    q.dim = 2;
    TEST_THROW (remap::buildP1Weights(source,q,opts,mpi_comm),std::runtime_error);
  }
}

TEUCHOS_UNIT_TEST (RemapBuilder, Segments)
{
  using namespace Albany;

  auto comm = getDefaultComm();
  const MPI_Comm mpi_comm = getMpiCommFromTeuchosComm(comm);
  const int rank = comm->getRank();
  const int size = comm->getSize();

  // 10 segments, x_i = (i/10)^2, element e owned by rank e%size
  auto xv = [](const int i) { return std::pow(i/10.0,2); };
  remap::SimplexMeshGeometry g;
  g.dim = 1;
  for (int e=0; e<10; ++e) {
    if (e%size==rank) {
      for (int v=0; v<2; ++v) {
        g.coords.push_back(xv(e+v));
        g.vert_gids.push_back(e+v);
        g.elem_verts.push_back(g.vert_gids.size()-1);
      }
      g.elem_gids.push_back(e);
    }
  }

  // Points, with the expected element and status
  const std::vector<double> x = {0.0, 0.0025, 0.01, 0.5, 0.81, 1.0, 1.0+1e-7, -0.3, 2.0};
  const std::vector<remap::gid_type> elem = {0, 0, 0, 7, 8, 9, 9, 0, 9};
  const std::vector<int> status = {0, 0, 0, 0, 0, 0, 1, 2, 2};
  remap::QueryPoints q;
  q.dim = 1;
  std::vector<int> mine;
  for (std::size_t i=0; i<x.size(); ++i) {
    if (static_cast<int>(i)%size==rank) {
      mine.push_back(i);
      q.coords.push_back(x[i]);
      q.gids.push_back(i);
    }
  }
  const auto w = remap::buildP1Weights(g,q,remap::RemapOptions(),mpi_comm);
  for (std::size_t r=0; r<mine.size(); ++r) {
    const int i = mine[r];
    TEST_EQUALITY (w.source_elem[r],elem[i]);
    TEST_EQUALITY (static_cast<int>(w.status[r]),status[i]);
    // The closest point of the element, i.e., x clamped to [0,1]
    const double xw = w.vals[2*r]*xv(w.col_gids[2*r]) + w.vals[2*r+1]*xv(w.col_gids[2*r+1]);
    TEST_ASSERT (std::fabs(xw-std::min(1.0,std::max(0.0,x[i])))<1e-14);
  }
}
