# Serial BLAS inside the package's numerical work, for results that do not
# depend on the session's thread counts.

const SERIAL_BLAS_LOCK = ReentrantLock()
const SERIAL_BLAS_DEPTH = Ref(0)
const SERIAL_BLAS_SAVED = Ref(1)

"""
    with_serial_blas(f)

`f()` with BLAS on one thread, restoring the session's setting when the
outermost such call returns. Multithreaded OpenBLAS splits its reductions,
and the factorisations of CHOLMOD and LAPACK that call it, by its thread
count, which then changes the last bits of every result; R-INLA's golden
protocol runs one thread too. Calls nest, also across tasks.
"""
function with_serial_blas(f)
    lock(SERIAL_BLAS_LOCK) do
        if SERIAL_BLAS_DEPTH[] == 0
            SERIAL_BLAS_SAVED[] = BLAS.get_num_threads()
            SERIAL_BLAS_SAVED[] == 1 || BLAS.set_num_threads(1)
        end
        SERIAL_BLAS_DEPTH[] += 1
    end
    try
        return f()
    finally
        lock(SERIAL_BLAS_LOCK) do
            SERIAL_BLAS_DEPTH[] -= 1
            SERIAL_BLAS_DEPTH[] == 0 && SERIAL_BLAS_SAVED[] != 1 && BLAS.set_num_threads(SERIAL_BLAS_SAVED[])
        end
    end
end
