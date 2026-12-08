# Profiles of one warm fit

`julia --project=benchmark -t 1 benchmark/profile.jl <numerics> <model> [delay]` (see its header for the stages); sampled every 5 ms, kidney_weibull every 0.5 ms.

```
glm_1e5, default numerics, 1 thread(s): fit 143.57 s (13% in garbage collection, 110228 MiB allocated); 19200 samples

The fit's stages (share of the samples):
  VB correction      11.3%
  latent marginals    0.1%
  summaries          73.7%
  θ posterior         7.4%
  compile             0.1%
  other               7.5%

The functions with the most samples of their own (share of the samples):
    6.3%  log  (log.jl)
    5.3%  *  (float.jl)
    4.7%  gc_sweep_page  (gc-stock.c)
    4.4%  _growend!  (array.jl)
    4.3%  abs  (float.jl)
    4.0%  dsterf_64_  (libopenblas64_.dylib)
    3.2%  getindex  (essentials.jl)
    3.2%  length  (essentials.jl)
    3.1%  +  (float.jl)
    2.9%  _log  (log.jl)
    2.7%  orthonormal_hermite  (gauss_hermite.jl)
    2.6%  Float64  (float.jl)
    2.6%  reinterpret  (essentials.jl)
    2.3%  getindex  (tuple.jl)
    1.9%  _tlv_get_addr  (libdyld.dylib)
```

```
glm_1e5, compat numerics, 1 thread(s): fit 208.11 s (6% in garbage collection, 34745 MiB allocated); 28278 samples

The fit's stages (share of the samples):
  VB correction      82.8%
  latent marginals    0.4%
  summaries           1.6%
  θ posterior        11.5%
  compile             0.0%
  other               3.7%

The functions with the most samples of their own (share of the samples):
   44.4%  iterate  (array.jl)
   36.0%  getindex  (essentials.jl)
    1.5%  gc_mark_outrefs  (gc-stock.c)
    1.0%  gmrflib_sequential_sum  (gmrflib_problem.jl)
    1.0%  _any  (anyall.jl)
    0.9%    ()
    0.9%  idxval_dot  (compat_engine.jl)
    0.7%  gc_sweep_page  (gc-stock.c)
    0.7%  length  (essentials.jl)
    0.5%  _setindex!  (array.jl)
    0.5%  _tlv_get_addr  (libdyld.dylib)
    0.5%  set_page_metadata  (gc-stock.h)
    0.5%  ==  (promotion.jl)
    0.5%  gc_mark_obj8  (gc-stock.c)
    0.4%  madvise  (libsystem_kernel.dylib)
```

```
glm_1e4, default numerics, 1 thread(s): fit 13.83 s (13% in garbage collection, 11873 MiB allocated); 1850 samples

The fit's stages (share of the samples):
  VB correction      12.5%
  latent marginals    0.2%
  summaries          75.2%
  θ posterior         6.3%
  compile             0.0%
  other               5.7%

The functions with the most samples of their own (share of the samples):
    6.9%  log  (log.jl)
    5.6%  _growend!  (array.jl)
    5.1%  *  (float.jl)
    4.5%  dsterf_64_  (libopenblas64_.dylib)
    3.6%  orthonormal_hermite  (gauss_hermite.jl)
    3.3%  length  (essentials.jl)
    3.1%  getindex  (tuple.jl)
    3.1%  +  (float.jl)
    3.1%  abs  (float.jl)
    3.0%  gc_sweep_page  (gc-stock.c)
    2.9%  _log  (log.jl)
    2.7%  Float64  (float.jl)
    2.2%  grow_to!  (array.jl)
    2.2%  reinterpret  (essentials.jl)
    2.1%  getindex  (essentials.jl)
```

```
glm_1e4, compat numerics, 1 thread(s): fit 4.29 s (16% in garbage collection, 3269 MiB allocated); 616 samples

The fit's stages (share of the samples):
  VB correction      42.5%
  latent marginals    0.8%
  summaries           8.3%
  θ posterior        36.0%
  compile             0.0%
  other              12.3%

The functions with the most samples of their own (share of the samples):
   20.0%  getindex  (essentials.jl)
   11.9%  iterate  (array.jl)
    3.9%  idxval_dot  (compat_engine.jl)
    3.7%  gc_mark_outrefs  (gc-stock.c)
    3.4%  length  (essentials.jl)
    3.4%  gmrflib_sequential_sum  (gmrflib_problem.jl)
    3.2%    ()
    2.4%  _tlv_get_addr  (libdyld.dylib)
    2.3%  _setindex!  (array.jl)
    2.1%  gc_mark_objarray  (gc-stock.c)
    1.9%  checkbounds  (abstractarray.jl)
    1.9%  gc_sweep_page  (gc-stock.c)
    1.9%  gc_mark_obj8  (gc-stock.c)
    1.8%  gc_try_claim_and_push  (gc-stock.c)
    1.8%  set_page_metadata  (gc-stock.h)
```

```
spacetime, default numerics, 1 thread(s): fit 25.46 s (13% in garbage collection, 23443 MiB allocated); 3538 samples

The fit's stages (share of the samples):
  VB correction       0.0%
  latent marginals    5.2%
  summaries          79.3%
  θ posterior         8.0%
  compile             0.1%
  other               7.4%

The functions with the most samples of their own (share of the samples):
    9.6%  log  (log.jl)
    7.1%  *  (float.jl)
    6.0%  _growend!  (array.jl)
    5.4%  abs  (float.jl)
    4.6%  getindex  (essentials.jl)
    4.4%  reinterpret  (essentials.jl)
    3.6%  +  (float.jl)
    3.4%  _log  (log.jl)
    3.0%  getindex  (tuple.jl)
    2.9%  length  (essentials.jl)
    2.3%  dsterf_64_  (libopenblas64_.dylib)
    2.2%  Float64  (float.jl)
    2.1%  _logsumexp_onepass_op  (logsumexp.jl)
    2.1%  _setindex!  (array.jl)
    2.1%  gc_sweep_page  (gc-stock.c)
```

```
spacetime, compat numerics, 1 thread(s): fit 22.79 s (28% in garbage collection, 31782 MiB allocated); 2774 samples

The fit's stages (share of the samples):
  VB correction       0.0%
  latent marginals   12.2%
  summaries           0.2%
  θ posterior        77.1%
  compile             0.0%
  other              10.5%

The functions with the most samples of their own (share of the samples):
   34.2%  getindex  (essentials.jl)
   10.1%  checkbounds  (abstractarray.jl)
    4.3%  _setindex!  (array.jl)
    4.0%  gc_mark_outrefs  (gc-stock.c)
    2.8%  gc_mark_objarray  (gc-stock.c)
    2.6%  gc_try_claim_and_push  (gc-stock.c)
    2.4%  gc_try_setmark_tag  (gc-stock.c)
    2.3%  gc_mark_obj8  (gc-stock.c)
    2.3%  iterate  (range.jl)
    2.2%  .Ldgemm_kernel_L4_M8_22  (libopenblas64_.dylib)
    1.9%  ==  (promotion.jl)
    1.6%  gc_sweep_page  (gc-stock.c)
    1.1%  <  (int.jl)
    1.0%  armpl_dsyrk_lower_minus!  (armpl_kernels.jl)
    1.0%  gc_sweep_pool_parallel  (gc-stock.c)
```

```
kidney_weibull, default numerics, 1 thread(s): fit 0.28 s (6% in garbage collection, 317 MiB allocated); 377 samples

The fit's stages (share of the samples):
  VB correction       9.3%
  latent marginals    0.3%
  summaries          70.3%
  θ posterior        13.3%
  compile             0.0%
  other               6.9%

The functions with the most samples of their own (share of the samples):
    7.7%  *  (float.jl)
    5.8%  log  (log.jl)
    5.8%  +  (float.jl)
    4.5%  reinterpret  (essentials.jl)
    4.5%  length  (essentials.jl)
    4.2%  _log  (log.jl)
    3.7%  _growend!  (array.jl)
    3.7%  abs  (float.jl)
    3.2%  gc_sweep_page  (gc-stock.c)
    3.2%  getindex  (tuple.jl)
    2.7%  getindex  (essentials.jl)
    2.1%  grow_to!  (array.jl)
    2.1%  dsterf_64_  (libopenblas64_.dylib)
    2.1%  muladd  (float.jl)
    1.9%  jl_gc_small_alloc_inner  (gc-stock.c)
```

