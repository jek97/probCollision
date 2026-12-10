#ifndef __COMMON_H__
#define __COMMON_H__

// Linux port: windows.h, Callisto and GLUT were removed. Collision queries go through
// geometry2d.h, timing/sampling through platform.h, and visualisation is written to
// CSV files (see scripts/plot_2d.py) instead of being drawn in a Callisto window.

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define M_SQRT_PI_2 sqrt(M_PI/2.0)
#define M_1_SQRT2PI 1.0/sqrt(M_PI*2.0)
#define M_DEG2RAD M_PI/180.0

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <ctime>

#include <vector>
#include <map>
#include <queue>
#include <list>
#include <set>
#include <deque>
#include <string>

#include <math.h>
#include <time.h>
#include <float.h>

#include "platform.h"
#include "geometry2d.h"
#include "matrix.h"
#include "gammafunc.h"

//*****************************************************************************
// utility routines
inline double mod2pi(double x) {
	double result = fmod(x, (2*M_PI));
	if (result < 0) { result += (2*M_PI); }
	return result;
}

inline double sqr(double x) {
	return x*x;
}

template <size_t dim>
inline Matrix<dim> sampleGaussian() {
	Matrix<dim> sample;
	for (size_t j = 0; j < dim; ++j) {
		sample[j] = normal();
	}
	return sample;
}

template <size_t dim>
inline Matrix<dim> sampleGaussian(const Matrix<dim>& mean, const Matrix<dim, dim>& var) {
	Matrix<dim> sample = sampleGaussian<dim>();
	Matrix<dim, dim> SVec, SVal;
	jacobi(var, SVec, SVal);
	for (size_t i = 0; i < dim; ++i) {
		if (SVal(i,i) < 0) {
			SVal(i,i) = 0;
		} else {
			SVal(i,i) = sqrt(SVal(i,i));
		}
	}
	return SVec * SVal * sample + mean;
}

inline double pdf(double x) {
	return exp(-0.5*x*x) * M_1_SQRT2PI;
}

// Standard normal cdf (through the regularized incomplete gamma function, as in the original)
inline double cdf(double x) {
	if (x < 0) {
		return 0.5 - 0.5*incompletegamma(0.5, 0.5*x*x);
	} else {
		return 0.5 + 0.5*incompletegamma(0.5, 0.5*x*x);
	}
}

// Mean and variance of a 1D Gaussian N(mean,var) truncated from above at x (keep y <= x).
// NB: this is the correct formula. The paper's Eqs. (1DtruncMu)/(1DtruncSigma) have the
// signs of the lambda*sigma and alpha*lambda terms flipped.
inline void truncate(double x, double mean, double var, double& newMean, double& newVar) {
	double stddev = sqrt(var); // evaluate standard deviation
	double y = (x - mean) / stddev; // number of standard deviations from the mean to the wall
	double z = pdf(y) / cdf(y); // inverse Mills ratio
	newMean = mean - z*stddev; 
	newVar = var*(1.0 - z*(y + z));
}

//*****************************************************************************

#include "bsp2D.h"

#include "car2D.h"

std::vector<Matrix<XDIM, XDIM> > A; // process matrix
std::vector<Matrix<XDIM, UDIM> > B; // input matrix
std::vector<Matrix<ZDIM, XDIM> > H; // measurement matrix

std::vector<Matrix<XDIM, UDIM> > V; // process noise matrix
std::vector<Matrix<ZDIM, ZDIM> > W; // measurement noise matrix

Matrix<XDIM, XDIM> P0; // initial state covariance
Matrix<UDIM, UDIM> M; // process noise covariance
Matrix<ZDIM, ZDIM> N; // measurement noise covariance

Matrix<XDIM, XDIM> C; // LQR state deviation cost
Matrix<UDIM, UDIM> D; // LQR input deviation cost

std::vector<Matrix<UDIM, XDIM> > L; // feedback matrix
std::vector<Matrix<XDIM, ZDIM> > K; // Kalman-gain matrix

std::vector<Matrix<2*XDIM> > y; // a priori means
std::vector<Matrix<2*XDIM, 2*XDIM> > R; // a priori beliefs

struct RRTNode {
	Matrix<XDIM> x;
	Matrix<UDIM> u;
	int bp;
};

struct PathNode {
	Matrix<XDIM> x;
	Matrix<UDIM> u;

	void serialize(std::ofstream & fptr) {
		serializeMatrix(fptr, x);
		serializeMatrix(fptr, u);
	}

	void deserialize(std::ifstream & fptr) {
		deserializeMatrix(fptr, x);
		deserializeMatrix(fptr, u);
	}
};

// Number of standard deviations the position distribution N(pos, R) can be scaled
// before it touches an obstacle (LQG-MP). The original rotated/scaled the Callisto
// environment by T = E^{-1/2} V^T and asked for the closest pair.
inline double computeConfidence(const Matrix<SDIM>& pos, const Matrix<SDIM,SDIM>& R)
{
	Matrix<SDIM,SDIM> EVec, EVal;
	jacobi(R, EVec, EVal);

	Matrix<SDIM,SDIM> invScale = zeros<2,2>();
	invScale(0,0) = 1/sqrt(EVal(0,0));
	invScale(1,1) = 1/sqrt(EVal(1,1));
	Matrix<SDIM,SDIM> T = invScale * ~EVec;

	double Tr[4] = {T(0,0), T(0,1), T(1,0), T(1,1)};
	return world.transformedClearance(Tr, pos[0], pos[1]);
}

#endif
