# 67_distance_sampling: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `dolphins.csv` | the 47 groups of pan-tropical spotted dolphins seen in a 1996 ship survey of the northern Gulf of Mexico: their locations (`x`, `y`, km, in a Lambert conformal conic projection), perpendicular distances from the line (`distance`, km) and sizes (`size`) | inlabru's `mexdolphin_sf$points`, from the dsm package's `mexdolphins` (Miller, Burt, Rexstad and Thomas, 2013, *Methods in Ecology and Evolution* 4, 1001–1010), from the NOAA Southeast Fisheries Science Center's survey |
| `transects.csv` | the vertices of the 387 segments of the transects (`segment`, `x`, `y`) | inlabru's `mexdolphin_sf$samplers` |
| `region.csv` | the vertices of the boundary of the survey region | inlabru's `mexdolphin_sf$ppoly` |
| `mesh_vertices.csv`, `mesh_triangles.csv` | the mesh that inlabru provides with the data: its vertices and triangles | inlabru's `mexdolphin_sf$mesh` |
| `simulated.csv` | a simulated survey of two transects with a per-transect visibility: the detections' locations, distances, transects and visibilities | simulated by `R/67_distance_sampling.qmd`, after Lindgren's inlabru article "LGCPs – Distance sampling and per-transect covariates" |
| `box_vertices.csv`, `box_triangles.csv` | a mesh of the simulated survey's area | built by `R/67_distance_sampling.qmd` with fmesher |

inlabru and dsm are distributed under the GNU General Public License
(version 2 or later), so these files are not checked in:
`R/67_distance_sampling.qmd` writes them when rendered (see `.gitignore`),
with doubles to 17 significant digits. The analyses follow the cited
articles; no text or code is copied from them.
