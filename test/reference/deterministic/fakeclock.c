/* Deterministic clock for R-INLA reference runs: every clock the C++
 * runtime and OpenMP use returns the same time, so R-INLA's timing-based
 * tuning (BLAS-1 cut-offs, sort cut-offs, adaptive thread numbers) takes the
 * same branch in every run. */
#include <time.h>
#include <sys/time.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <mach/mach_time.h>

static int fake_clock_gettime(clockid_t clk, struct timespec *ts)
{
	(void) clk;
	ts->tv_sec = 1000;
	ts->tv_nsec = 0;
	return 0;
}

static uint64_t fake_clock_gettime_nsec_np(clockid_t clk)
{
	(void) clk;
	return 1000000000000ULL;
}

static int fake_gettimeofday(struct timeval *tv, void *tz)
{
	(void) tz;
	if (tv) {
		tv->tv_sec = 1000;
		tv->tv_usec = 0;
	}
	return 0;
}

static uint64_t fake_mach_absolute_time(void)
{
	return 1000000000000ULL;
}

static uint64_t fake_mach_continuous_time(void)
{
	return 1000000000000ULL;
}

__attribute__((constructor)) static void announce(void)
{
	if (getenv("FAKECLOCK_VERBOSE"))
		fprintf(stderr, "fakeclock: loaded\n");
}

typedef struct {
	const void *replacement;
	const void *replacee;
} interpose_t;

__attribute__((used)) static const interpose_t interposers[] __attribute__((section("__DATA,__interpose"))) = {
	{(const void *) fake_clock_gettime, (const void *) clock_gettime},
	{(const void *) fake_clock_gettime_nsec_np, (const void *) clock_gettime_nsec_np},
	{(const void *) fake_gettimeofday, (const void *) gettimeofday},
	{(const void *) fake_mach_absolute_time, (const void *) mach_absolute_time},
	{(const void *) fake_mach_continuous_time, (const void *) mach_continuous_time},
};
