# rw2diid's φ prior (the hook in src/latent/rw2d.jl): R-INLA computes its
# eigenvalues with R's fft(), which INLACompatGPL's library holds.

INLA.rw2diid_eigenvalues(::GPLBackend, n1::Integer, n2::Integer) =
    INLA.rinla_rw2diid_eigenvalues((z; inverse = false) -> INLACompatGPL.r_fft(z; inverse = inverse), n1, n2)
