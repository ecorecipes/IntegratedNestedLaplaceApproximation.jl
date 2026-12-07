# 66_plot_sampling: data and provenance

| File | Content | Source and licence |
|---|---|---|
| `nests.csv` | the locations (`x`, `y`, km) of the 647 gorilla nests in the Kagwene Gorilla Sanctuary, Cameroon | inlabru's `gorillas_sf$nests`, from spatstat.data's `gorillas` (Funwi-Gabga and Mateu, 2012, *Stochastic Environmental Research and Risk Assessment* 26, 793–811) |
| `plot_nests.csv` | the locations of the 238 nests inside the plots | inlabru's `gorillas_sf$plotsample$nests` |
| `plots.csv` | the vertices of the 28 plots (`plot`, `x`, `y`), clipped to the survey region | inlabru's `gorillas_sf$plotsample$plots` |
| `counts.csv` | the number of nests in each plot (`count`) and its area (`area`, km²) | inlabru's `gorillas_sf$plotsample$counts` |
| `boundary.csv` | the vertices of the boundary of the survey region | inlabru's `gorillas_sf$boundary` |
| `mesh_vertices.csv`, `mesh_triangles.csv` | the mesh that inlabru provides with the data: its vertices and triangles | inlabru's `gorillas_sf$mesh` |

The data were collected by the Wildlife Conservation Society
Takamanda-Mone Landscape Project (WCS-TMLP), which spatstat.data asks its
users to acknowledge, and provided by Funwi-Gabga Neba (A.P.E.S. Database
Project, Max Planck Institute for Evolutionary Anthropology). inlabru and
spatstat.data are distributed under the GNU General Public License
(version 2 or later), so these files are not checked in:
`R/66_plot_sampling.qmd` writes them when rendered (see `.gitignore`),
with doubles to 17 significant digits. The analyses follow the cited
article; no text or code is copied from it.
