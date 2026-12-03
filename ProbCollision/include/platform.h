#ifndef __PLATFORM_H__
#define __PLATFORM_H__

// Portable replacements for the Windows-only pieces of the original code
// (QueryPerformanceCounter-based Timer and rand()-based sampling).

#include <chrono>
#include <cstdint>
#include <random>

class Timer
{
public:
	Timer() : running(false) {}

	bool start() {
		if (running) return false;
		t0 = clock::now();
		running = true;
		return true;
	}

	bool stop() {
		if (!running) return false;
		t1 = clock::now();
		running = false;
		return true;
	}

	double interval_S()  const { return std::chrono::duration<double>(t1 - t0).count(); }
	double interval_mS() const { return interval_S() * 1e3; }
	double interval_uS() const { return interval_S() * 1e6; }

private:
	typedef std::chrono::steady_clock clock;
	clock::time_point t0, t1;
	bool running;
};

// Single global random engine so runs are reproducible with --seed.
inline std::mt19937_64& rng() {
	static std::mt19937_64 engine(12345);
	return engine;
}

inline void seedRng(uint64_t seed) {
	rng().seed(seed);
}

// uniform random sample in [0,1)
inline double uniform() {
	static std::uniform_real_distribution<double> dist(0.0, 1.0);
	return dist(rng());
}

inline double uniform(double low, double high) {
	return low + uniform()*(high - low);
}

// random sample from N(0,1)
inline double normal() {
	static std::normal_distribution<double> dist(0.0, 1.0);
	return dist(rng());
}

// random sample from N(mean,stddev^2)
inline double normal(double mean, double stddev) {
	return stddev * normal() + mean;
}

#endif
