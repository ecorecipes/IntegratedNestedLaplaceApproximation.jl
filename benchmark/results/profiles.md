# Profiles of one warm fit

`julia --project=benchmark -t 1 benchmark/profile.jl <numerics> <model> [delay]` (see its header for the stages), at the commit of `machine.txt`; sampled every 5 ms, kidney_weibull every 0.5 ms.

```
glm_1e5, default numerics, 1 thread(s): fit 42.01 s (24% in garbage collection, 34643 MiB allocated); 5138 samples

The fit's stages (share of the samples):
  VB correction          37.7%
  latent marginals        0.3%
  summaries: kld          7.8%
  summaries: mode        10.2%
  summaries: quantiles    8.3%
  summaries: other        3.5%
  θ posterior            17.0%
  compile                 0.2%
  other                  15.0%

The functions with the most samples of their own (share of the samples):
    5.8%  _tlv_get_addr  (libdyld.dylib)
    4.5%  gc_mark_outrefs  (gc-stock.c)
    3.6%  abs  (float.jl)
    3.3%  reinterpret  (essentials.jl)
    3.2%  exp  (libopenlibm.4.0.dylib)
    2.6%  set_page_metadata  (gc-stock.h)
    2.4%  gc_try_claim_and_push  (gc-stock.c)
    2.4%  _setindex!  (array.jl)
    2.3%  _jl_invoke  (gf.c)
    2.2%  madvise  (libsystem_kernel.dylib)
    2.1%  getindex  (essentials.jl)
    2.1%  erfc  (libopenlibm.4.0.dylib)
    2.1%  gc_mark_objarray  (gc-stock.c)
    2.0%  sig_match_fast  (gf.c)
    2.0%  gc_mark_obj8  (gc-stock.c)
```

```
glm_1e5, compat numerics, 1 thread(s): fit 37.75 s (29% in garbage collection, 32247 MiB allocated); 5028 samples

The fit's stages (share of the samples):
  VB correction          16.1%
  latent marginals        3.5%
  summaries: kld          0.0%
  summaries: mode         0.0%
  summaries: quantiles    0.0%
  summaries: other       12.0%
  θ posterior            51.5%
  compile                 0.1%
  other                  16.7%

The functions with the most samples of their own (share of the samples):
    8.0%  gc_mark_outrefs  (gc-stock.c)
    7.5%  gmrflib_sequential_sum  (gmrflib_problem.jl)
    6.4%  getindex  (essentials.jl)
    4.2%  idxval_dot  (compat_engine.jl)
    3.4%  _setindex!  (array.jl)
    3.2%  gc_sweep_page  (gc-stock.c)
    3.1%  length  (essentials.jl)
    2.7%  set_page_metadata  (gc-stock.h)
    2.6%  gc_mark_obj8  (gc-stock.c)
    2.4%  madvise  (libsystem_kernel.dylib)
    2.2%  ==  (promotion.jl)
    2.2%  _tlv_get_addr  (libdyld.dylib)
    1.9%    ()
    1.9%  checkbounds  (abstractarray.jl)
    1.5%  -  (int.jl)
```

```
glm_1e4, default numerics, 1 thread(s): fit 4.49 s (26% in garbage collection, 3464 MiB allocated); 595 samples

The fit's stages (share of the samples):
  VB correction          32.8%
  latent marginals        4.9%
  summaries: kld         10.1%
  summaries: mode         7.6%
  summaries: quantiles    8.6%
  summaries: other        3.0%
  θ posterior            18.7%
  compile                 0.0%
  other                  14.5%

The functions with the most samples of their own (share of the samples):
    6.2%  _tlv_get_addr  (libdyld.dylib)
    5.2%  gc_mark_outrefs  (gc-stock.c)
    4.9%  gc_mark_obj8  (gc-stock.c)
    3.9%  gc_try_claim_and_push  (gc-stock.c)
    3.4%  gc_try_setmark_tag  (gc-stock.c)
    3.4%  &  (int.jl)
    3.2%  abs  (float.jl)
    3.0%  reinterpret  (essentials.jl)
    3.0%  gc_mark_objarray  (gc-stock.c)
    3.0%  _jl_invoke  (gf.c)
    2.5%  exp  (libopenlibm.4.0.dylib)
    2.4%  _setindex!  (array.jl)
    2.4%  erfc  (libopenlibm.4.0.dylib)
    2.4%  muladd  (float.jl)
    2.2%  _logsumexp_onepass_op  (logsumexp.jl)
```

```
glm_1e4, compat numerics, 1 thread(s): fit 3.33 s (33% in garbage collection, 3043 MiB allocated); 396 samples

The fit's stages (share of the samples):
  VB correction          12.6%
  latent marginals        1.8%
  summaries: kld          0.0%
  summaries: mode         0.0%
  summaries: quantiles    0.0%
  summaries: other       20.5%
  θ posterior            47.7%
  compile                 0.0%
  other                  17.4%

The functions with the most samples of their own (share of the samples):
    5.1%  getindex  (essentials.jl)
    3.8%  idxval_dot  (compat_engine.jl)
    3.5%  -  (int.jl)
    3.3%    ()
    3.0%  gc_mark_outrefs  (gc-stock.c)
    3.0%  gmrflib_sequential_sum  (gmrflib_problem.jl)
    3.0%  gc_mark_obj8  (gc-stock.c)
    2.8%  gc_try_setmark_tag  (gc-stock.c)
    2.8%  gc_sweep_page  (gc-stock.c)
    2.5%  checkbounds  (abstractarray.jl)
    2.5%  _setindex!  (array.jl)
    2.5%  length  (essentials.jl)
    2.5%  gc_try_claim_and_push  (gc-stock.c)
    2.3%  _tlv_get_addr  (libdyld.dylib)
    2.3%  gc_mark_objarray  (gc-stock.c)
```

```
spacetime, default numerics, 1 thread(s): fit 6.67 s (30% in garbage collection, 7457 MiB allocated); 835 samples

The fit's stages (share of the samples):
  VB correction           0.0%
  latent marginals       14.9%
  summaries: kld         10.9%
  summaries: mode        11.3%
  summaries: quantiles   10.7%
  summaries: other        2.5%
  θ posterior            29.8%
  compile                 0.0%
  other                  20.0%

The functions with the most samples of their own (share of the samples):
    9.3%  _setindex!  (array.jl)
    5.7%  .Ldgemm_kernel_L4_M8_22  (libopenblas64_.dylib)
    5.4%  gc_mark_outrefs  (gc-stock.c)
    4.9%  getindex  (essentials.jl)
    4.7%  reinterpret  (essentials.jl)
    4.1%  erfc  (libopenlibm.4.0.dylib)
    4.0%  abs  (float.jl)
    4.0%  gc_mark_obj8  (gc-stock.c)
    3.5%  exp  (libopenlibm.4.0.dylib)
    3.5%  gc_try_claim_and_push  (gc-stock.c)
    3.4%  gc_mark_objarray  (gc-stock.c)
    2.6%  length  (essentials.jl)
    2.5%  gc_try_setmark_tag  (gc-stock.c)
    2.0%  _logsumexp_onepass_op  (logsumexp.jl)
    2.0%  muladd  (float.jl)
```

```
spacetime, compat numerics, 1 thread(s): fit 18.11 s (19% in garbage collection, 10972 MiB allocated); 2300 samples

The fit's stages (share of the samples):
  VB correction           0.0%
  latent marginals       16.8%
  summaries: kld          0.0%
  summaries: mode         0.0%
  summaries: quantiles    0.0%
  summaries: other        0.3%
  θ posterior            70.8%
  compile                 0.0%
  other                  12.1%

The functions with the most samples of their own (share of the samples):
   37.3%  getindex  (essentials.jl)
   12.5%  checkbounds  (abstractarray.jl)
    4.7%  _setindex!  (array.jl)
    2.7%  gc_mark_outrefs  (gc-stock.c)
    2.6%  iterate  (range.jl)
    2.1%  gc_try_claim_and_push  (gc-stock.c)
    2.0%  gc_mark_obj8  (gc-stock.c)
    1.9%  .Ldgemm_kernel_L4_M8_22  (libopenblas64_.dylib)
    1.6%  gc_mark_objarray  (gc-stock.c)
    1.6%  ==  (promotion.jl)
    1.6%  gc_try_setmark_tag  (gc-stock.c)
    1.5%  armpl_dsyrk_lower_minus!  (armpl_kernels.jl)
    1.1%  idxval_dot  (compat_engine.jl)
    1.0%  getindex  (abstractarray.jl)
    1.0%  getproperty  (Base_compiler.jl)
```

```
kidney_weibull, default numerics, 1 thread(s): fit 0.11 s (0% in garbage collection, 85 MiB allocated); 154 samples

The fit's stages (share of the samples):
  VB correction          20.1%
  latent marginals        0.0%
  summaries: kld         10.4%
  summaries: mode         3.2%
  summaries: quantiles    9.7%
  summaries: other        2.6%
  θ posterior            31.8%
  compile                 0.0%
  other                  22.1%

The functions with the most samples of their own (share of the samples):
    8.4%  _tlv_get_addr  (libdyld.dylib)
    5.8%  muladd  (float.jl)
    3.9%  reinterpret  (essentials.jl)
    3.9%  abs  (float.jl)
    2.6%  _setindex!  (array.jl)
    2.6%  gc_sweep_page  (gc-stock.c)
    2.6%  __ulock_wait2  (libsystem_kernel.dylib)
    2.6%  jfptr_MUL._71268.1  (sys.dylib)
    2.6%  &  (int.jl)
    1.9%  exp_impl  (exp.jl)
    1.9%  erfc  (libopenlibm.4.0.dylib)
    1.9%  _platform_memmove  (libsystem_platform.dylib)
    1.9%  +  (float.jl)
    1.9%  gc_mark_objarray  (gc-stock.c)
    1.9%  std_logpdf  (float.jl)
```
