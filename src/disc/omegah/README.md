# Node sets and side sets in the Omega_h discretization

This page explains how Albany gets node sets and side sets from an Omega_h mesh, and what a mesh
has to satisfy for them to work. It is not specific to any test. (The statements about the `exo2osh`
converter refer to the Omega_h version pinned in `cmake/GetOrInstallOmegah.cmake`.)

## In short

- An Omega_h mesh has no node sets or side sets as such. Its entities are *classified* on geometric
  model entities, each identified by a dimension and an id, e.g. `(1, 3)` is the model edge 3.
  Albany defines a node set or a side set as a list of such model entities.
- **A mesh entity has a single class**, so sets cannot overlap: two sets can't contain the same edge.
- Every side set also provides a node set with the same name: the vertices of its edges (corners
  included). So, to prescribe a boundary condition on the nodes of a side set, use its name.
- A mesh needs *interior* vertices (classified on the model *region*, i.e. dimension = mesh
  dimension). Anything that treats boundary and interior vertices differently, e.g., the SPR error
  estimate of the mesh adaptation, loops forever without them.

## Where the sets come from

Set `Mesh Creation Method` in the Omega_h mesh parameters:

- **`OshFile`** (with `Input Filename`): the sets are the entries of the mesh's `class_sets` that are
  listed in `Mark Parts`. A name must be in `class_sets`, must have at least one model entity, and
  must contain *exactly one* of `node_set` or `side_set`, since that is how Albany tells which kind
  it is. Otherwise Albany throws. (A set that is in `class_sets` but whose entities were all
  overwritten when the mesh was made, see below, is *not* an error: it is silently empty.)
- **`Box1D`, `Box2D`**: the sets are predefined, with no `Mark Parts`:

  | | `NodeSet0` | `NodeSet1` | `NodeSet2` | `NodeSet3` |
  |---|---|---|---|---|
  | 2D box | x = 0 | x = 1 | y = 0 | y = 1 |

  `SideSet0..3` are the same four sides (in 1D, `NodeSet0/1` and `SideSet0/1` are the two end
  points). The box node sets include the corners: each one is its edge plus its two corner vertices.
  The sets are not implemented for `Box3D`.

Example (a basal mesh read from a file, in an extruded problem):

    Side Set Discretizations:
      Side Sets: [basalside, upperside]
      basalside:
        Method: Omegah
        Mesh Creation Method: OshFile
        Input Filename: mesh.osh
        Mark Parts: [boundary_side_set_1, boundary_side_set_2, boundary_side_set_3]

    Dirichlet BCs:
      SDBC on NS extruded_boundary_side_set_1 for DOF U0: 0.0

## How a set is built

For each listed (or predefined) set, Albany marks the *owned* entities classified on any of its
model entities:

- node set: the vertices;
- side set: the sides (edges in 2D), and, for `OshFile` and box meshes, also **their vertices**
  (they are marked "downward"). That is why a side set `X` is also available as a node set `X`.

Both kinds are declared to the problem (`MeshSpecs`: `nsNames` contains the side set names too), and
they are recomputed from the classification after each mesh adaptation, so they survive adaptation.

For an extruded mesh built on top of an Omega_h basal mesh, the names are derived from the basal
ones: node sets `extruded_X` and `basal_X` for each basal node set `X` (including those that come
from side sets), plus `lateral`, `bottom`, `top`; side sets `extruded_X` for each basal side set `X`,
plus `basalside`, `upperside` and `lateralside`. `lateralside` is the union of *all* the basal side
sets (without duplicates), so it covers the whole lateral boundary as long as the basal side sets
cover the whole boundary of the basal mesh.

## Making an `.osh` mesh from an Exodus file (`exo2osh`)

`exo2osh [--classify-with node_sets,side_sets] in.exo out.osh` classifies the mesh like this:

1. every side (edge in 2D) starts as interior if it has two elements, and as exposed (boundary)
   otherwise;
2. each node set, in file order: every side *all of whose vertices are in the set* becomes a boundary
   side with the id of that set (only if `node_sets` is requested);
3. each side set, in file order: its sides become boundary sides with the id of that set (only if
   `side_sets` is requested);
4. the class of each vertex is derived from the sides around it: it takes the lowest dimension (and
   the id) among them; if two different ids meet at a vertex, or the vertex is not touched by exactly
   two sides with that id, it becomes a *model vertex*, with no id.

By default both kinds are used. Consequences:

- **The last set that contains a side wins.** So a set that is contained in the sets that come after
  it (e.g. a "whole boundary" set listed before the pieces) ends up empty, and so do node sets when
  side sets cover the same sides: the side sets are processed last.
- **Vertices where two sets meet belong to neither**: they are model vertices. (The predefined box
  node sets list their corner vertices explicitly.) If a boundary condition must include them, take
  the node set as the vertices of the *side set*: a corner is then in both neighboring sets.
- **A node set with interior nodes is harmful.** In particular a node set containing every node
  makes every side a boundary side, so no vertex is classified as interior. `Omega_h::project_by_fit`
  (used by the SPR error estimate of the mesh adaptation) then never returns: it spreads a fit
  outward from interior vertices until every vertex is reached. It does check that interior
  vertices exist, but with Kokkos and `NDEBUG` (release builds) `OMEGA_H_CHECK` is compiled out.

So, for a mesh meant to be used with Omega_h, in the Exodus file:

- make the side sets a partition of the boundary: disjoint, and covering all of it. Use as many
  pieces as you need to tell the boundary conditions apart;
- have no node set with interior nodes, and no node set that overlaps another one;
- convert with `--classify-with side_sets` (the node sets, which cover the same sides, would be
  overwritten anyway), mark the side sets in `Mark Parts`, and use the side set names also where a
  node set is needed (e.g., `extruded_<side set>` for Dirichlet conditions).

An example is the MISMIP meshes (`tests/landIce/AsciiMeshes/MISMIP_coarse/README.md`).
