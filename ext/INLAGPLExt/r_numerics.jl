# R's splines, optimize() and the digits of as.character() (the hooks in
# src/numerics/r_numerics.jl): INLACompatGPL's ports of R's code.

function INLA.r_spline_coefficients(::GPLBackend, x::AbstractVector{Float64}, y::AbstractVector{Float64}, method::Symbol)
    method === :fmm && return INLACompatGPL.r_fmm_spline(x, y)
    method === :natural && return INLACompatGPL.r_natural_spline(x, y)
    return INLACompatGPL.r_hyman_spline(x, y)
end
INLA.r_spline_eval(::GPLBackend, x, y, b, c, d, u) = INLACompatGPL.r_spline_eval(x, y, b, c, d, u)
INLA.brent_minimize(::GPLBackend, f, lower::Float64, upper::Float64, tol::Float64) =
    INLACompatGPL.r_brent_fmin(f, lower, upper, tol)
INLA.r_character_value(::GPLBackend, x::Float64) = INLACompatGPL.r_character_value(x)
