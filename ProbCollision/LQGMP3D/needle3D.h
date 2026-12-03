#ifndef __NEEDLE3D_H__
#define __NEEDLE3D_H__


// Linux port: Callisto/GLUT removed, see geometry3d.h and platform.h.

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// constant definitions
#define M_SQRT_PI_2 sqrt(M_PI/2.0)
#define M_1_SQRT2PI 1.0/sqrt(M_PI*2.0)
#define M_DEG2RAD M_PI/180.0
#define INFTY 9e9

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
#include <stack>

#include <math.h>
#include <time.h>
#include <float.h>

#include <string>

#include "platform.h"
#include "geometry3d.h"
#include "matrix.h"
#include "gammafunc.h"

#define ZDIM 3

#define SAVEFILE "needlePathX.txt"

int skip = 4;

double Xrange, Yrange, Zrange;
double speed;
double needleSteeringRadius;
double maxCurvature;
double maxTwist;

double dt; 
double factor;

Matrix<3> goal;

std::vector<Matrix<6,6> > A; // process matrix
std::vector<Matrix<6,3> > B; // input matrix
std::vector<Matrix<6,6> > N; // state noise covariance

std::vector<Matrix<ZDIM,6> > H; // measurement matrix
std::vector<Matrix<3,6> > L; // feedback matrix
std::vector<Matrix<6,ZDIM> > K; // Kalman-gain matrix

Matrix<6,6> P0; // initial state covariance
Matrix<ZDIM, ZDIM> Q; // measurement noise covariance
Matrix<6,6> M; // process noise covariance
Matrix<6,6> C; // LQR state deviation cost
Matrix<3,3> D; // LQR input deviation cost

std::vector<Matrix<12> > y; // a priori means
std::vector<Matrix<12,12> > R; // a priori beliefs

struct TreeNode {
	Matrix<4,4> T;
	double v, w, k;

	TreeNode() {
		T = identity<4>();
		v = 0; w = 0; k = maxCurvature;
	}
	
	int bp;
	double depth;
	
	std::vector<int> children;
};

struct PathNode {
	Matrix<4,4> T;
	double v, w, k;

	PathNode() {
		T = identity<4>();
		v = 0; w = 0; k = maxCurvature;
	}

	void serialize(std::ofstream & fptr) {
		serializeMatrix(fptr, T);
		fptr << " " << v << " " << w << " " << k;
	}

	void deserialize(std::ifstream & fptr) {
		deserializeMatrix(fptr, T);
		fptr >> v >> w >> k;
	}
};

struct Obstacle {
	Matrix<3> a;
	double b;
	Matrix<3> intpt;

	Obstacle(Matrix<3>& avec, double bval, Matrix<3>& pt): a(avec), b(bval), intpt(pt) {};
};

std::vector<Obstacle> obs;
geom3::World world; // replaces the Callisto obstacle group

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

template <size_t size>
inline Matrix<size> sampleUniform(const Matrix<size>& mean, const Matrix<size, size>& var) 
{
	Matrix<size> sample;
	for (size_t j = 0; j < size; ++j) {
		sample[j] = 2*(uniform()-0.5) * sqrt(3.0 * var(j,j));
	}
	return sample + mean;
}

template <size_t _numRows, size_t _numColumns>
inline void rndMatrix(Matrix<_numRows, _numColumns>& q, double low, double high){
	for(size_t i = 0; i < _numRows; ++i) {
		for(size_t j = 0; j < _numColumns; ++j) {
			q(i,j) = uniform(low,high);
		}
	}
}

inline Matrix<3,3> cpMatrix(const Matrix<3>& a) {
	Matrix<3,3> A;
	A(0,0) = 0;       A(0,1) = -a(2,0); A(0,2) = a(1,0);
	A(1,0) = a(2,0);  A(1,1) = 0;       A(1,2) = -a(0,0);
	A(2,0) = -a(1,0); A(2,1) = a(0,0);  A(2,2) = 0;
	return A;
}

inline Matrix<3,3> rotFromErr(const Matrix<3,1>& q) {
	double rr = q(0,0)*q(0,0)+q(1,0)*q(1,0)+q(2,0)*q(2,0);
	if (rr == 0) {
		return identity<3>();
	} else {
		double r = sqrt(rr);
		//printf_s("%24.24g ", cos(r) - 1);
		return cpMatrix(q * (sin(r) / r)) + identity<3>() * cos(r) + (q*~q) * ((1 - cos(r)) / rr);
		//return cpMatrix(q * (sin(r) / r)) + identity<3>() * cos(r) + (q*~q)/rr - (q*~q)*(cos(r)/rr);
	}
}

inline Matrix<3,1> errFromRot(const Matrix<3,3>& R) {
	Matrix<3,1> q;
	q(0,0) = R(2,1) - R(1,2);
	q(1,0) = R(0,2) - R(2,0);
	q(2,0) = R(1,0) - R(0,1);

	double r = sqrt(q(0,0)*q(0,0)+q(1,0)*q(1,0)+q(2,0)*q(2,0));
	double t = R(0,0) + R(1,1) + R(2,2) - 1;

	if (r == 0) {
		return zeros<3,1>();
	} else {
		return q * (atan2(r, t) / r);
	}
}

inline Matrix<4,4> transFromErr(const Matrix<6,1>& x) {
	Matrix<4,4> X;
	X = identity<4>();
	X.insert(0,0, rotFromErr(x.subMatrix<3,1>(3,0)));
	X.insert(0,3, x.subMatrix<3,1>(0,0));
	return X;
}

inline double pdf(double x) {
	return exp(-0.5*x*x) * M_1_SQRT2PI;
}

inline double cdf(double x) {
	if (x < 0) {
		return 0.5 - 0.5*incompletegamma(0.5, 0.5*x*x);
	} else {
		return 0.5 + 0.5*incompletegamma(0.5, 0.5*x*x);
	}

	//return 0.5*(1.0 + erf(x*M_SQRT1_2));
}

inline void truncate(double x, double mean, double var, double& newMean, double& newVar) {
	double stddev = sqrt(var);
	double y = (x - mean) / stddev;
	double z = pdf(y) / cdf(y);
	//std::cout << "y: " << y << " z: " << z << " (y+z): " << (y+z) << " pdf(y): " << pdf(y) << " cdf(y): " << cdf(y) << std::endl;
	newMean = mean - z*stddev;
	//newVar = var*(1.0 - y*z - z*z);
	newVar = var*(1.0 - z*(y + z));
	//std::cout << "newVar: " << newVar << std::endl;
}

#endif
