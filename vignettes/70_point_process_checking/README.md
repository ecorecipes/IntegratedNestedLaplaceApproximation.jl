# 70_point_process_checking: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `nests.csv` | the locations (`x`, `y`, km) of 647 gorilla nests in the Kagwene Gorilla Sanctuary, Cameroon | inlabru's `gorillas_sf$nests`, from spatstat.data's `gorillas` (Funwi-Gabga and Mateu, 2012, *Stochastic Environmental Research and Risk Assessment* 26, 793–811) |
| `boundary.csv` | the vertices of the boundary of the survey region | inlabru's `gorillas_sf$boundary` |
| `mesh_vertices.csv`, `mesh_triangles.csv` | the mesh that inlabru provides with the data: its vertices and triangles | inlabru's `gorillas_sf$mesh` |
| `vegetation.csv` | the vegetation type of the 220 × 180 cells of the map of the region, with the coordinates of the cells' centres (`x`, `y`, km) | inlabru's `gorillas_sf_gcov()$vegetation`, from spatstat.data's `gorillas.extra` |
| `vegetation_extent.csv` | the extent of the map (`xmin`, `xmax`, `ymin`, `ymax`, km) | as `vegetation.csv` |

The data were collected by the Wildlife Conservation Society
Takamanda-Mone Landscape Project (WCS-TMLP), which spatstat.data asks its
users to acknowledge, and provided by Funwi-Gabga Neba (A.P.E.S. Database
Project, Max Planck Institute for Evolutionary Anthropology). inlabru and
spatstat.data are distributed under the GNU General Public License
(version 2 or later), so these files are not checked in:
`R/70_point_process_checking.qmd` writes them when rendered (see
`.gitignore`), with doubles to 17 significant digits. The analyses follow
the cited articles; no text or code is copied from them.
