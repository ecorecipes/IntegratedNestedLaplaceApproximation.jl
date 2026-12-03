# The platform's C maths library, for INLACompat only: Apple's libm (in
# libSystem) on macOS, glibc's libm.so.6 on Linux. R-INLA's reference build
# calls it directly for lgamma (its `gsl_sf_lngamma`), cos, sin and tan, and
# its GSL for exp, log, pow, hypot and the rest; fmesher's C++ calls it for
# atan2 and, where the compiler pairs sin and cos, sincos (Apple's
# __sincos_stret), and R for exp, log, log1p and `^`. Julia's own functions
# (pure Julia, or openlibm) round differently from these in the last bit for
# about 1% of arguments (and SpecialFunctions' loggamma from lgamma for 14%),
# so INLACompat calls the system library wherever R-INLA's stack does.
# ExactNumerics never calls these. On other platforms they call
# openlibm, the C library Julia ships. R-INLA's own C takes exp, log, log1p,
# expm1 and pow from Arm's libamath instead, which amath.jl ports.

const SYSTEM_LIBM = Sys.isapple() ? "/usr/lib/libSystem.B.dylib" : Sys.islinux() ? "libm.so.6" : Base.libm_name

for f in (:exp, :log, :expm1, :log1p, :sin, :cos, :tan, :asin, :acos, :atan)
    @eval $(Symbol(:libm_, f))(x::Float64) = ccall(($(QuoteNode(f)), SYSTEM_LIBM), Float64, (Float64,), x)
end
for f in (:pow, :atan2, :hypot)
    @eval $(Symbol(:libm_, f))(x::Float64, y::Float64) =
        ccall(($(QuoteNode(f)), SYSTEM_LIBM), Float64, (Float64, Float64), x, y)
end

# sin and cos together, as compilers pair them: Apple's __sincos_stret, which
# differs from sin and cos in the last bit for about 0.1% of arguments.
@static if Sys.isapple()
    libm_sincos(x::Float64) = ccall((:__sincos_stret, SYSTEM_LIBM), NTuple{2, Float64}, (Float64,), x)
else
    function libm_sincos(x::Float64)
        s, c = Ref{Float64}(0.0), Ref{Float64}(0.0)
        ccall((:sincos, SYSTEM_LIBM), Cvoid, (Float64, Ref{Float64}, Ref{Float64}), x, s, c)
        return (s[], c[])
    end
end

# lgamma through lgamma_r, which computes the same values without writing
# the global signgam.
function libm_lgamma(x::Float64)
    sign = Ref{Cint}(0)
    return ccall((:lgamma_r, SYSTEM_LIBM), Float64, (Float64, Ref{Cint}), x, sign)
end

"""
    libm_exp(x), libm_log(x), libm_expm1(x), libm_log1p(x), libm_sin(x),
    libm_cos(x), libm_tan(x), libm_asin(x), libm_acos(x), libm_atan(x),
    libm_pow(x, y), libm_atan2(y, x), libm_hypot(x, y), libm_sincos(x),
    libm_lgamma(x)

The functions of the platform's C maths library (Apple's libm on macOS,
glibc's on Linux), with its rounding and special values (`NaN` rather than
an error outside the domain). Only [`INLACompat`](@ref) uses them, where
R-INLA, fmesher or R call that library, so that the results agree with
R-INLA's to the last bit.
"""
libm_exp
