# CategoricalArrays' ordered arrays are R's ordered factors: inla() codes them
# with R's default for ordered factors, contr.poly (src/frontend/contrasts.jl).
module INLACategoricalArraysExt

using CategoricalArrays: CategoricalArray, isordered
using IntegratedNestedLaplaceApproximation: IntegratedNestedLaplaceApproximation as INLA

INLA.ordered_factor(column::CategoricalArray) = isordered(column)

end
