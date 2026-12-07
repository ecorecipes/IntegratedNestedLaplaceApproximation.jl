# Workflows

GitHub Actions on GitHub-hosted runners.

| workflow | what |
|---|---|
| `CI.yml`, job `public-refs` | `dev/check_public_refs.jl`: the code and docs cite only public sources, never the development repository's private notes or a developer's paths (Linux, a minute) |
| `CI.yml`, job `standalone` | the suite without INLACompatGPL (`ci/test_standalone.jl`: an environment without the companion, `INLA_TEST_GPL=false`) on macOS arm64 (`macos-26`), Linux (`ubuntu-latest`) and Windows (`windows-latest`) |
| `CI.yml`, job `companion` | the suite with INLACompatGPL (`Pkg.test()`, R-INLA's parity) on macOS arm64; the companion from EcorecipesRegistry |
| `Documentation.yml` | builds the documentation and deploys it to GitHub Pages (`deploydocs` in `docs/make.jl`: `main` as `dev/`, tags as their versions) |
| `TagBot.yml` | tags and GitHub releases of the versions registered in EcorecipesRegistry, daily (its `scripts/sync_registry.jl` commits versions without the Registrator comments that trigger TagBot in General) |
| `CompatHelper.yml` | weekly pull requests widening `[compat]`, against General and EcorecipesRegistry |

The companion's own workflows are those of
[INLACompatGPL.jl](https://github.com/ecorecipes/INLACompatGPL.jl): its tests on macOS (arm64 and Intel),
Linux (x64 and arm64) and Windows, TagBot and CompatHelper.

## Platforms

INLACompat's parity with R-INLA is defined on macOS arm64, where R-INLA's
official binary was built and the goldens were made (macOS 27, Apple M1
Max), so the parity suite (`companion`) runs on `macos-26`, GitHub's arm64
image. If Apple's libm there differs from the reference machine's in a
function the goldens use, its bit-for-bit checks will say so; a self-hosted
runner on the reference machine is then the fallback.

The standalone suite runs on macOS arm64, Linux and Windows. Its checks of
`INLACompat` that need no companion (fmesher's meshes, R-INLA's own code)
call the platform's C maths library where R-INLA's stack does: Apple's on
macOS, glibc's on Linux and openlibm on Windows
(`src/numerics/system_libm.jl`), and compare with the macOS goldens: bit
for bit on macOS arm64 only, and elsewhere within tolerances or by the
invariants of what the last bits can change, such as a mesh's triangles
(`test/reference/README.md`, "Platforms"). The Linux job gates like the
macOS one since it passed four consecutive runs on main. The Windows job
keeps `continue-on-error` (`experimental` in the matrix), so that its failures
show in the run without failing it, until it has passed for a while.

A dispatched run (`gh workflow run CI --ref <branch> -f test_files="spde
bru"`) runs only the given test files and directories (`INLA_TEST_FILES`),
in every job, and each standalone job prints the runner's CPU
(`versioninfo()`), on which x86-64's BLAS kernels and SIMD widths depend.
With `-f parity_log=true`, the standalone jobs also print each of their
comparisons with R-INLA's goldens, its gap and its tolerance
(`INLA_PARITY_LOG`, `test/golden.jl`), to measure a tolerance on other
CPUs; a comparison that fails reports its gap in any run.

## The owner's settings

* **`DOCUMENTER_KEY`** (optional): an SSH deploy key with write access, its
  private half as the secret `DOCUMENTER_KEY` (`DocumenterTools.genkeys()`
  prints both). With it, TagBot's tags trigger the documentation's
  deployment and CompatHelper's pull requests trigger CI; the companion's
  CompatHelper reads `COMPATHELPER_PRIV`, a deploy key of its own
  repository. The ecorecipes organisation disables deploy keys, so both
  are unset: the documentation deploys with `GITHUB_TOKEN`, and versions
  are tagged by hand, which deploys their documentation.
* **Pages**: Settings → Pages → deploy from the branch `gh-pages`, after
  the first deployment has made it.
* **Workflow permissions**: the organisation keeps the workflows' default
  token read-only, and a repository cannot raise it, so each workflow
  declares the permissions it needs (TagBot: contents and issues write,
  pull requests read).
* **The first tag**: GitHub refuses `GITHUB_TOKEN` tags and releases of a
  commit that changes workflow files, as the first release's root commit
  does, so `v0.1.0` is tagged and released by hand; TagBot tags later
  versions.

## INLACompatGPL from the registry

The companion and its JLL come from EcorecipesRegistry: the jobs that
install them add it first, and `Project.toml` has no `[sources]` entries.
To work on the core against an unreleased change of the companion,
`Pkg.develop(path = "path/to/INLACompatGPL.jl")` in the environment
overrides the registry's version.
