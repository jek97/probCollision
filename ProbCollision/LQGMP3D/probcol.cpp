// Estimating probability of collision for a bevel-tip steerable needle in 3D
// (Patil, van den Berg, Alterovitz, ICRA 2012). Linux port of the original
// Visual Studio / Callisto program. See README.md in the repository root.

#include "needle3D.h"

//*****************************************************************************
// Output of intermediate results for plotting (replaces Callisto drawing)

std::string outDir;   // empty: no visualisation output
int visSamples = 200; // number of Monte Carlo trajectories written for plotting

static std::ofstream openOut(const std::string& name) {
	std::ofstream f((outDir + "/" + name).c_str(), std::ios::out);
	if (!f) {
		std::cerr << "Cannot write " << outDir << "/" << name << std::endl;
		std::exit(1);
	}
	f << std::setprecision(12);
	return f;
}

static void writeGaussian(std::ofstream& f, int k, const Matrix<3>& m, const Matrix<3,3>& S) {
	f << k << "," << m[0] << "," << m[1] << "," << m[2] << ","
	  << S(0,0) << "," << S(0,1) << "," << S(0,2) << "," << S(1,1) << "," << S(1,2) << "," << S(2,2) << "\n";
}

static const char* gaussHeader = "k,mx,my,mz,sxx,sxy,sxz,syy,syz,szz\n";

//*****************************************************************************

inline Matrix<4,4> stepT(const Matrix<4,4>& T, const Matrix<3>& v, const Matrix<3>& w, double dt) {
	Matrix<4,4> U = zeros<4,4>();
	U.insert(0,0, cpMatrix(w));
	U.insert(0,3, v);
	return T*exp(dt*U);
}

inline void createInputs(Matrix<3>& v, Matrix<3>& w, double twist, double curvature)
{
	v(0,0) = 0;
	v(1,0) = 0;
	v(2,0) = speed;

	w(0,0) = speed * curvature;
	w(1,0) = 0;
	w(2,0) = twist;
}

inline void createABN(Matrix<6,6>& A, Matrix<6,3>& B, Matrix<6,6>& N, const Matrix<3>& v, const Matrix<3>& w, const Matrix<6,6>& M, double dt) {
	Matrix<6,6> F = zeros<6,6>();
	F.insert(0,0, -cpMatrix(w));
	F.insert(0,3, -cpMatrix(v));
	F.insert(3,3, -cpMatrix(w));

	Matrix<6,3> G = zeros<6,3>();
	G(2,0) = 1;
	G(3,2) = 1;
	G(5,1) = 1;

	A = exp(dt*F);
	B = (dt/6.0) * (G + 4*exp(dt*F*0.5)*G + A*G); // trapezoid integration approximation
	N = (dt/6.0) * (M + 4*exp(dt*F*0.5)*M*~exp(dt*F*0.5) + A*M*~A); // trapezoid integration approximation
}

static inline geom3::Vec toVec(const Matrix<3>& m) { return geom3::Vec(m[0], m[1], m[2]); }
static inline Matrix<3> toMat(const geom3::Vec& v) { Matrix<3> m; m[0] = v.x; m[1] = v.y; m[2] = v.z; return m; }

// T = E^{-1/2} V^T for R = V E V^T: maps the position distribution to a unit sphere.
static Matrix<3,3> whitening(const Matrix<3,3>& R) {
	Matrix<3,3> EVec, EVal;
	jacobi(R, EVec, EVal);
	Matrix<3,3> invScale = zeros<3,3>();
	invScale(0,0) = 1/sqrt(EVal(0,0));
	invScale(1,1) = 1/sqrt(EVal(1,1));
	invScale(2,2) = 1/sqrt(EVal(2,2));
	return invScale * ~EVec;
}

static inline void toArray(const Matrix<3,3>& T, double a[9]) {
	for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) a[3*i+j] = T(i,j);
}

// LQG-MP: number of standard deviations to the closest obstacle
inline double computeConfidence(const Matrix<3>& pos, const Matrix<3,3>& R)
{
	double T[9];
	toArray(whitening(R), T);
	std::vector<geom3::ClosestPair> res = world.closestPairs(T, toVec(pos));
	return res.empty() ? INFTY : res[0].distance;
}

inline double dist(const Matrix<4,4>& T, const Matrix<3>& point)
{
	Matrix<3> proj_point = ~T.subMatrix<3,3>(0,0) * (point - T.subMatrix<3,1>(0,3));
	double y = proj_point(2,0);
	if (y > 0) {
		return INFTY;
	}
	double x = sqrt(proj_point(0,0)*proj_point(0,0) + proj_point(1,0)*proj_point(1,0));
	if (x == 0) {
		return -y;
	}
	double r = (x*x + y*y) / (2*x);
	if (r < needleSteeringRadius) {
		return INFTY;
	}
	return atan2(-y, r-x) * r;
}

int nearestNeighbor(const Matrix<3>& point, const std::vector<TreeNode>& tree)
{
	int closest = -1;
	double mindist = INFTY;
	if (!world.segmentCollides(toVec(point), toVec(tree[0].T.subMatrix<3,1>(0,3)))) {
		closest = 0;
		mindist = factor*sqrt(tr(~(tree[0].T.subMatrix<3,1>(0,3) - point) * (tree[0].T.subMatrix<3,1>(0,3) - point)));
	}

	std::stack<int> st;
	for (int i = 0; i < (int) tree[0].children.size(); ++i) {
		st.push(tree[0].children[i]);
	}

	while (!st.empty()) {
		int i = st.top();
		st.pop();
		double d = dist(tree[i].T, point);
		if (tree[i].T(2,3) < 0) { // do not expand nodes outside entry plane
			d = INFTY;
		}
		if (d < INFTY) {
			if (factor*d + tree[i].depth * speed * dt < mindist) {
				if (!world.segmentCollides(toVec(point), toVec(tree[i].T.subMatrix<3,1>(0,3)))) {
					closest = i;
					mindist = factor*d + tree[i].depth * speed * dt;
				}
			}
			for (int c = 0; c < (int) tree[i].children.size(); ++c) {
				st.push(tree[i].children[c]);
			}
		}
	}

	return closest;
}

// Obstacles: convex polygons read from an environment file
//   <npoly>  then per polygon: <npts> x1 y1 z1 ... xn yn zn
void initObstacles(const std::string& envFile)
{
	Matrix<3> v1, v2, a, intpt;
	double b, len;
	int npoly, npts;

	std::ifstream fptr(envFile.c_str(), std::ios::in);
	if (!fptr) {
		std::cerr << "Cannot open environment file " << envFile << std::endl;
		std::exit(1);
	}
	fptr >> npoly;

	for(int i = 0; i < npoly; ++i) {
		fptr >> npts;
		std::vector<double> p(3*npts);
		for(int j = 0; j < npts; ++j) {
			fptr >> p[3*j] >> p[3*j+1] >> p[3*j+2];
		}

		geom3::Polygon poly;
		for (int j = 0; j < npts; ++j) poly.v.push_back(geom3::Vec(p[3*j], p[3*j+1], p[3*j+2]));
		world.obstacles.push_back(poly);

		// Supporting plane a^T x <= b (orientation from the vertex order) and an interior point
		v1[0] = p[6] - p[3]; v1[1] = p[7] - p[4]; v1[2] = p[8] - p[5];
		v2[0] = p[0] - p[3]; v2[1] = p[1] - p[4]; v2[2] = p[2] - p[5];
		a[0] = v1[1]*v2[2] - v2[1]*v1[2];
		a[1] = v2[0]*v1[2] - v1[0]*v2[2];
		a[2] = v1[0]*v2[1] - v2[0]*v1[1];
		len = sqrt(tr(a*~a));
		a = -a / len;
		b = a[0]*p[3] + a[1]*p[4] + a[2]*p[5];
		intpt[0] = 0.5*(p[0] + p[6]); intpt[1] = 0.5*(p[1] + p[7]); intpt[2] = 0.5*(p[2] + p[8]);
		obs.push_back(Obstacle(a, b, intpt));
	}
}

void initEnvironment(const std::string& envFile)
{
	Xrange = 10.0;
	Yrange = 10.0;
	Zrange = 10.0;

	speed = 1.0;
	needleSteeringRadius = 5.0;
	maxTwist = 2.0*M_PI;
	maxCurvature = 1.0/needleSteeringRadius;

	dt = 0.25;
	factor = 1.3;

	goal[0] = 0.5 * Xrange; goal[1] = 0.5 * Yrange; goal[2] = 1.0 * Zrange;

	initObstacles(envFile);
}

void rrt(std::ofstream & fptr)
{
	std::vector<TreeNode> tree;

	TreeNode n;
	n.T = identity<4>();
	n.T.insert(0,3, goal);
	n.bp = -1;
	n.depth = -1;
	tree.push_back(n);

	bool found = false;

	int node;
	Matrix<3> v;
	Matrix<3> w;

	while (!found)
	{
		Matrix<3> point;
		do {
			if (uniform() < 0.2) {
				point(0,0) = Xrange * uniform(); point(1,0) = Yrange * uniform(); point(2,0) = -1.0;
			} else {
				point(0,0) = Xrange * uniform(); point(1,0) = Yrange * uniform(); point(2,0) = Zrange * uniform();
			}
			node = nearestNeighbor(point, tree);
		} while (node == -1);

		if (node == 0) {
			TreeNode goalnode;
			goalnode.bp = 0;
			goalnode.depth = 0;
			goalnode.T = tree[0].T;
			goalnode.w = 0;

			Matrix<3> z = (tree[0].T.subMatrix<3,1>(0,3) - point);
			z = z / sqrt(tr(~z*z));
			Matrix<3> random_point;
			do {
				random_point(0,0) = uniform(); random_point(1,0) = uniform(); random_point(2,0) = uniform();
			} while (tr(~random_point * random_point) > 1);
			Matrix<3> y = random_point - z * tr(~random_point * z);
			y = y / sqrt(tr(~y*y));
			Matrix<3> x = cpMatrix(y) * z;

			goalnode.T.insert(0,0, x);
			goalnode.T.insert(0,1, y);
			goalnode.T.insert(0,2, z);

			node = (int) tree.size();
			tree[0].children.push_back(node);
			tree.push_back(goalnode);
		}

		createInputs(v, w, (2.0 * maxTwist * uniform()) - maxTwist, maxCurvature);

		TreeNode newnode;
		newnode.bp = node;
		newnode.depth = tree[node].depth + speed*dt;
		newnode.T = stepT(tree[node].T, v, w, -dt);
		newnode.w = w(2,0);
		newnode.k = w(0,0)/speed;
		newnode.v = speed;

		if (world.segmentCollides(toVec(newnode.T.subMatrix<3,1>(0,3)), toVec(tree[newnode.bp].T.subMatrix<3,1>(0,3)))) { // collision
			if (tree[newnode.bp].bp == 0) {
				tree.pop_back();
				tree[0].children.pop_back();
			}
		} else {
			tree[node].children.push_back((int) tree.size());
			tree.push_back(newnode);

			if (newnode.T(2,3) < 0.0) {
				found = true;
			}
		}
	}

	std::vector<PathNode> path;
	int i = (int) tree.size() - 1;

	while (i != 0) {
		PathNode stage;

		stage.T = tree[i].T;

		stage.w = tree[i].w;
		stage.v = tree[i].v;
		stage.k = tree[i].k;

		path.push_back(stage);

		i = tree[i].bp;
	}

	fptr << (int) path.size();
	for (int i = 0; i < (int) path.size(); ++i) {
		path[i].serialize(fptr);
	}
	fptr << std::endl;
}

//-------------------------------------------------------------------------------------------------

// Local convex region of free space around N(pos, R) (original heuristic): obstacles are
// processed by increasing distance in the whitened space; each contributes its supporting
// plane, and obstacles behind an accepted plane are discarded.
void query(const Matrix<3>& pos, const Matrix<3,3>& R, std::vector<std::pair<Matrix<3>, double> >& cvx)
{
	Matrix<3,3> T = whitening(R);
	Matrix<3,3> invT = !T;
	double Ta[9];
	toArray(T, Ta);

	std::vector<geom3::ClosestPair> results = world.closestPairs(Ta, toVec(pos));
	int num_pairs = (int)results.size();

	std::set<int> valid, invalid;
	for(int it1 = 0; it1 < num_pairs; ++it1)
	{
		if (invalid.find(it1) != invalid.end())
			continue;

		if (results[it1].distance > 3.5)
			break;

		// hack! (original: exact float equality and no bounds check on it1+1)
		if (it1 + 1 < num_pairs && fabs(results[it1].distance - results[it1+1].distance) < 1e-9)
		{
			Matrix<3> p0 = invT*toMat(results[it1].p0);
			Matrix<3> p1 = invT*toMat(results[it1].p1);

			Matrix<3> n = (p0 - p1);
			n = -n/sqrt(tr(~n*n));

			cvx.push_back(std::make_pair(n, tr(~n*p1)));

			invalid.insert(it1);
			invalid.insert(it1+1);
		} // equidistant
		else
		{
			valid.insert(results[it1].objID);

			Obstacle& o1 = obs[results[it1].objID];

			for(int it2 = it1 + 1; it2 < num_pairs; ++it2) {
				if (results[it2].distance > 3.5)
					break;

				Obstacle& o2 = obs[results[it2].objID];
				if ( tr(~o1.a*o2.intpt) >= o1.b) {
					invalid.insert(it2);
				}
			}
		} // not equidistant
	}

	for(std::set<int>::iterator it = valid.begin(); it != valid.end(); ++it) {
		Obstacle& o = obs[*it];
		cvx.push_back(std::make_pair(o.a, o.b));
	}
}

double probSuccessBoole(const Matrix<3>& x, const Matrix<3,3>& S, std::vector<std::pair<Matrix<3>, double> >& cvx)
{
	double pb = 0.0;
	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		Matrix<3>& a = cvx[i].first;
		double b = cvx[i].second;
		pb += (1.0 - cdf((b - tr(~a*x))/(sqrt(tr(~a*S*a)))));
	}
	return (1.0 - pb);
}

double probSuccess(const Matrix<3>& x, const Matrix<3,3>& S, std::vector<std::pair<Matrix<3>, double> >& cvx)
{
	double ps = 1.0;
	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		Matrix<3>& a = cvx[i].first;
		double b = cvx[i].second;
		ps *= cdf((b - tr(~a*x))/(sqrt(tr(~a*S*a))));
	}
	return ps;
}

// Truncation of the joint distribution N(x, S) (12-D: 6-D pose deviation and its estimate,
// in the local frame of the nominal pose (phat, Rhat)). The truncation is computed on the
// world-frame position marginal and lifted back to 12-D by Gaussian conditioning, which is
// equivalent to the paper's formulation because the constraints only involve the position.
double lqgmpTruncation(const Matrix<12>& x, const Matrix<12,12>& S, const Matrix<3>& phat, const Matrix<3,3>& Rhat,
					   Matrix<12>& xTrunc, Matrix<12,12>& STrunc, std::vector<std::pair<Matrix<3>, double> >& cvx)
{
	xTrunc = x;
	STrunc = S;

	double ps = 1.0;

	Matrix<3> xp = phat + Rhat*x.subMatrix<3,1>(0,0);
	Matrix<3,3> Sp = Rhat * S.subMatrix<3,3>(0,0) * ~Rhat;

	Matrix<3> xDelta;
	Matrix<3,3> SDelta;

	xDelta.reset();
	SDelta.reset();

	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		std::pair<Matrix<3>, double>& c = cvx[i];

		Matrix<3> a;
		a = c.first;

		double b = c.second;

		double yMean, yVar, yNewMean, yNewVar;
		Matrix<3> xyCovar, L;

		yMean = tr(~a*xp);
		yVar = tr(~a*Sp*a);

		truncate(b, yMean, yVar, yNewMean, yNewVar);

		xyCovar = Sp*a;
		L = (xyCovar/yVar);

		double ratio1 = (yNewVar/yVar);
		xDelta += L*(yNewMean - yMean);

		SDelta += ((ratio1 - 1.0)*yVar)*(L*~L);

		double ratio2 = cdf((b - tr(~a*xp))/(sqrt(tr(~a*Sp*a))));

		ps *= ratio2;
	}

	xp += xDelta;
	Sp += SDelta;

	Matrix<3> pbar = ~Rhat*(xp - phat);
	Matrix<3,3> Sbar = ~Rhat*Sp*Rhat;

	// Conditional
	Matrix<12,3> Lambda;
	Lambda.reset();
	Lambda.insert<3,3>(0,0,identity<3>());

	Matrix<3,3> SigmaY = ~Lambda * S * Lambda;
	Matrix<12,3> SigmaXY = S * Lambda;

	Matrix<12,3> K = SigmaXY * !SigmaY;

	xTrunc += K*(pbar - ~Lambda*x);
	STrunc += K*(Sbar - ~Lambda*S*Lambda)*~K;

	checkNaN(xTrunc);
	checkNaN(STrunc);

	return ps;
}

void preprocess(const std::vector<PathNode>& path)
{
	int l = (int) path.size();

	A.resize(l); // process matrix
	B.resize(l); // input matrix
	N.resize(l); // process noise matrix
	H.resize(l); // measurement matrix
	L.resize(l); // feedback matrix
	K.resize(l); // Kalman-gain matrix

	P0 = identity<6>() * 0.05;
	Q = identity<ZDIM>() * 0.1;
	M = identity<6>() * 0.001;
	C = identity<6>();
	D = identity<3>();

	// Jacobians
	Matrix<3> v;
	Matrix<3> w;
	l = (int) path.size() - 1;
	for (int k = 0; k <= l; ++k) {
		createInputs(v, w, path[k].w, path[k].k);
		createABN(A[k], B[k], N[k], v, w, M, dt);
	}

	// LQR
	Matrix<6,6> S;
	S = C;
	for (int k = l - 1; k != -1; --k) {
		L[k] = -!(~B[k]*S*B[k] + D)*~B[k]*S*A[k];
		S = C + ~A[k]*S*A[k] + ~A[k]*S*B[k]*L[k];
	}

	// Kalman
	Matrix<6,6> P;
	P = P0;
	for (int k = 1; k <= l; ++k) {
		P = A[k-1]*P*~A[k-1] + N[k-1];

		H[k].reset();

		// dependent on measurement model !!!!!!
		H[k].insert(0,0, path[k].T.subMatrix<1,3>(0,0));
		H[k].insert(1,0, path[k].T.subMatrix<1,3>(1,0));
		H[k].insert(2,0, path[k].T.subMatrix<1,3>(2,0));

		K[k] = P*~H[k]*!(H[k]*P*~H[k] + Q);
		P = (identity<6>() - K[k]*H[k])*P;
	}
}

// Monte Carlo ground truth: closed-loop simulation on SE(3) with LQR feedback and a Kalman filter.
double simulate(const std::vector<PathNode>& path, int num_samples, bool vis = false)
{
	int l = (int) path.size() -1;

	preprocess(path);

	// Simulate
	Matrix<6> x_est;
	Matrix<4,4> T_true;

	Matrix<3> u;
	Matrix<6> m;

	Matrix<ZDIM> n;
	Matrix<ZDIM> z;
	Matrix<6,6> P;

	int fail = 0;

	std::ofstream fvis;
	if (vis) {
		fvis = openOut("mc_samples.csv");
		fvis << "sample,k,x,y,z,collided\n";
	}

	for (int s = 0; s < num_samples; ++s)
	{
		bool draw = vis && s < visSamples;

		P = P0;
		x_est = zeros<6,1>();
		T_true = path[0].T * transFromErr(sampleGaussian(x_est, P0));

		if (draw) fvis << s << ",0," << T_true(0,3) << "," << T_true(1,3) << "," << T_true(2,3) << ",0\n";

		for (int k = 1; k <= l; ++k)
		{
			Matrix<3,1> v;
			Matrix<3,1> w;
			createInputs(v, w, path[k-1].w, path[k-1].k);

			u = L[k-1]*x_est;

			v(2,0) += u(0,0);
			w(2,0) += u(1,0);
			w(0,0) += u(2,0);

			m = sampleGaussian(zeros<6,1>(), N[k-1]);
			v += m.subMatrix<3,1>(0,0);
			w += m.subMatrix<3,1>(3,0);

			// Cache earlier values for collision checks
			geom3::Vec prev(T_true(0,3), T_true(1,3), T_true(2,3));

			T_true = stepT(T_true, v, w, dt);
			x_est = A[k-1]*x_est + B[k-1]*u;

			geom3::Vec cur(T_true(0,3), T_true(1,3), T_true(2,3));
			bool col = world.segmentCollides(prev, cur);
			if (draw) fvis << s << "," << k << "," << cur.x << "," << cur.y << "," << cur.z << "," << (col ? 1 : 0) << "\n";
			if (col) {
				++fail;
				break;
			}

			// Measurement update
			n = sampleGaussian(zeros<ZDIM,1>(), Q);

			// dependent of measurement model !!!!
			z(0,0) = T_true(0,3) - path[k].T(0,3);
			z(1,0) = T_true(1,3) - path[k].T(1,3);
			z(2,0) = T_true(2,3) - path[k].T(2,3);

			z += n;
			x_est = x_est + K[k] * (z - H[k]*x_est);
		}
	}

	return (double)fail/(double)num_samples;
}

// Baselines on the unconditional a priori distributions: LQG-MP and Boole's bound.
void computeQuality(const std::vector<PathNode>& path, bool vis, bool lqgmp, bool boole, double & plqgmp, double & pboole)
{
	int l = (int) path.size();

	preprocess(path);

	R.resize(l);

	R[0].reset();
	R[0].insert(0,0,P0);

	for (int k = 1; k < l; ++k) {

		Matrix<12,12> Y;
		Matrix<12,6+ZDIM> V;

		Y.insert(0,0, A[k-1]);
		Y.insert(0,6, B[k-1]*L[k-1]);
		Y.insert(6,0, K[k]*H[k]*A[k-1]);
		Y.insert(6,6, A[k-1] + B[k-1]*L[k-1] - K[k]*H[k]*A[k-1]);

		V.insert(0,0, identity<6>());
		V.insert(0,6, zeros<6,3>());
		V.insert(6,0, K[k]*H[k]);
		V.insert(6,6, K[k]);

		Matrix<6+ZDIM,6+ZDIM> Z = zeros<6+ZDIM,6+ZDIM>();
		Z.insert(0,0, N[k-1]);
		Z.insert(6,6, Q);

		R[k] = Y*R[k-1]*~Y + V*Z*~V;
	}

	if (lqgmp) {
		double quality = 1;
		for (int k = 0; k < l; ++k) {
			double conf = computeConfidence(path[k].T.subMatrix<3,1>(0,3), path[k].T.subMatrix<3,3>(0,0) * R[k].subMatrix<3,3>(0,0) * ~path[k].T.subMatrix<3,3>(0,0));
			double prob = incompletegamma(1.5, 0.5*conf*conf);
			quality *= prob;
		}
		plqgmp = (1 - quality);
	}

	if (vis) {
		std::ofstream f = openOut("uncond.csv");
		f << gaussHeader;
		for (int i = 0; i < l; ++i) {
			writeGaussian(f, i, path[i].T.subMatrix<3,1>(0,3), path[i].T.subMatrix<3,3>(0,0) * R[i].subMatrix<3,3>(0,0) * ~path[i].T.subMatrix<3,3>(0,0));
		}
	}

	if (boole)
	{
		double pb = 1.0;

		// for each time step
		for(int k = 0; k < l; ++k)
		{
			Matrix<3> xk = path[k].T.subMatrix<3,1>(0,3);
			Matrix<3,3> Sk = path[k].T.subMatrix<3,3>(0,0) * R[k].subMatrix<3,3>(0,0) * ~path[k].T.subMatrix<3,3>(0,0);

			std::vector<std::pair<Matrix<3>, double> > cvx;
			query(xk, Sk, cvx);

			pb *= probSuccessBoole(xk, Sk, cvx);
		}
		pboole = (1 - pb);
	}
}

// The paper's method: conditional a priori distributions with truncation at every stage.
double computeLQGMPTruncate(const std::vector<PathNode>& path, bool vis = false, double* time_ms = NULL)
{
	Timer t;
	t.start();

	int l = (int) path.size();

	preprocess(path);

	y.resize(l);
	R.resize(l);

	y[0].reset();
	R[0].reset();
	R[0].insert(0,0,P0);

	Matrix<12> yTrunc;
	Matrix<12,12> RTrunc;

	double ps = 1.0;

	// Kalman
	Matrix<6,6> P = P0;

	for (int k = 1; k < l; ++k)
	{
		Matrix<12,12> Y;
		Matrix<12,6+ZDIM> V;

		// Truncate
		std::vector<std::pair<Matrix<3>, double> > cvx;
		Matrix<3> phat = path[k-1].T.subMatrix<3,1>(0,3);
		Matrix<3,3> Rhat = path[k-1].T.subMatrix<3,3>(0,0);
		query(phat + Rhat*y[k-1].subMatrix<3,1>(0,0), Rhat * R[k-1].subMatrix<3,3>(0,0) * ~Rhat, cvx);

		ps *= lqgmpTruncation(y[k-1], R[k-1], phat, Rhat, yTrunc, RTrunc, cvx);

		P = A[k-1]*P*~A[k-1] + N[k-1];

		H[k].reset();

		// dependent on measurement model !!!!!!
		H[k].insert(0,0, path[k].T.subMatrix<1,3>(0,0));
		H[k].insert(1,0, path[k].T.subMatrix<1,3>(1,0));
		H[k].insert(2,0, path[k].T.subMatrix<1,3>(2,0));

		K[k] = P*~H[k]*!(H[k]*P*~H[k] + Q);
		P = (identity<6>() - K[k]*H[k])*P;

		Y.insert(0,0, A[k-1]);
		Y.insert(0,6, B[k-1]*L[k-1]);
		Y.insert(6,0, K[k]*H[k]*A[k-1]);
		Y.insert(6,6, A[k-1] + B[k-1]*L[k-1] - K[k]*H[k]*A[k-1]);

		V.insert(0,0, identity<6>());
		V.insert(0,6, zeros<6,3>());
		V.insert(6,0, K[k]*H[k]);
		V.insert(6,6, K[k]);

		Matrix<6+ZDIM,6+ZDIM> Z = zeros<6+ZDIM,6+ZDIM>();
		Z.insert(0,0, N[k-1]);
		Z.insert(6,6, Q);

		y[k] = Y*yTrunc;
		R[k] = Y*RTrunc*~Y + V*Z*~V;
	}

	t.stop();
	if (time_ms) *time_ms = t.interval_mS();

	if (vis)
	{
		std::ofstream f = openOut("cond.csv");
		f << gaussHeader;
		std::ofstream g = openOut("path.csv");
		g << "k,x,y,z\n";
		for (int i = 0; i < l; ++i) {
			Matrix<3> phat = path[i].T.subMatrix<3,1>(0,3);
			Matrix<3,3> Rhat = path[i].T.subMatrix<3,3>(0,0);
			writeGaussian(f, i, phat + Rhat*y[i].subMatrix<3,1>(0,0), Rhat * R[i].subMatrix<3,3>(0,0) * ~Rhat);
			g << i << "," << phat[0] << "," << phat[1] << "," << phat[2] << "\n";
		}
	}

	return (1.0 - ps);
}

//*****************************************************************************
// Drivers

static std::vector<std::vector<PathNode> > readPaths(const std::string& file, int maxPaths)
{
	std::ifstream fptr(file.c_str(), std::ios::in);
	if (!fptr) {
		std::cerr << "Cannot open " << file << std::endl;
		std::exit(1);
	}
	std::vector<std::vector<PathNode> > paths;
	int len;
	while ((maxPaths < 0 || (int)paths.size() < maxPaths) && (fptr >> len)) {
		std::vector<PathNode> path(len);
		for (int i = 0; i < len; ++i) {
			path[i].deserialize(fptr);
		}
		if (!fptr) break;
		paths.push_back(path);
	}
	return paths;
}

static void writeEnvironment() {
	std::ofstream f = openOut("obstacles.csv");
	f << "id,x,y,z\n";
	for (size_t i = 0; i < world.obstacles.size(); ++i) {
		for (size_t j = 0; j < world.obstacles[i].v.size(); ++j) {
			const geom3::Vec& v = world.obstacles[i].v[j];
			f << i << "," << v.x << "," << v.y << "," << v.z << "\n";
		}
	}
}

// Compares all estimators on one plan (paper Fig. 4a/4d).
void testPlan(const std::string& file, int samples)
{
	std::vector<std::vector<PathNode> > paths = readPaths(file, 1);
	if (paths.empty()) { std::cerr << "No path in " << file << std::endl; std::exit(1); }
	const std::vector<PathNode>& path = paths[0];
	bool vis = !outDir.empty();
	if (vis) writeEnvironment();

	double plqgmp = 0, pboole = 0, ptrunc = 0, psampling = 0, ttrunc = 0;

	ptrunc = computeLQGMPTruncate(path, vis, &ttrunc);
	Timer t; t.start();
	psampling = simulate(path, samples, vis);
	t.stop();
	computeQuality(path, vis, true, true, plqgmp, pboole);

	std::cout << std::setprecision(6);
	std::cout << "Plan: " << file << " (" << path.size() << " stages)" << std::endl;
	std::cout << "  Monte Carlo (" << samples << " samples): " << psampling
	          << "   [" << t.interval_mS()/samples << " ms per sample]" << std::endl;
	std::cout << "  Truncation (paper method):  " << ptrunc << "   [" << ttrunc << " ms]" << std::endl;
	std::cout << "  LQG-MP:                     " << plqgmp << std::endl;
	std::cout << "  Boole (unconditional):      " << pboole << std::endl;
	if (vis) std::cout << "Plot data written to " << outDir << "/" << std::endl;
}

// Monte Carlo estimates with an increasing number of samples, 'runs' times each (paper Fig. 4c).
void mcConvergence(const std::string& file, int runs, const std::string& outFile)
{
	std::vector<std::vector<PathNode> > paths = readPaths(file, 1);
	if (paths.empty()) { std::cerr << "No path in " << file << std::endl; std::exit(1); }
	const std::vector<PathNode>& path = paths[0];

	int ns[19] = {50,100,200,300,400,500,600,700,800,900,1000,1250,1500,1750,2000,2250,2500,2750,3000};
	std::ofstream fptr2(outFile.c_str(), std::ios::out);

	for(int i = 0; i < 19; ++i) {
		Timer t; t.start();
		for(int j = 0; j < runs; ++j) {
			double psampling = simulate(path, ns[i], false);
			fptr2 << std::setprecision(10) << psampling << " ";
		}
		fptr2 << std::endl;
		t.stop();
		std::cout << "Finished processing " << ns[i] << " samples in " << t.interval_S() << " secs" << std::endl;
	}
	std::cout << "Written " << outFile << std::endl;
}

// All estimators on a set of plans; one line "sampling truncate lqgmp boole" per plan,
// the same column order as the original 3D results.txt.
void generateStats(const std::string& file, int numPaths, int samples, const std::string& outFile)
{
	std::vector<std::vector<PathNode> > paths = readPaths(file, numPaths);
	std::ofstream results(outFile.c_str(), std::ios::out);

	double ttruncate = 0, tsampling = 0, tlqgmp = 0, tboole = 0;
	double etrunc = 0, elqgmp = 0, eboole = 0;
	int failed = 0;

	for(size_t p = 0; p < paths.size(); ++p)
	{
		const std::vector<PathNode>& path = paths[p];
		std::ostringstream row;
		try {
			double pctruncate = 0.0, pcsampling = 0.0, pclqgmp = 0.0, pcboole = 0.0;
			Timer t;

			t.start(); pcsampling = simulate(path, samples, false); t.stop(); tsampling += t.interval_mS();
			row << pcsampling << " ";

			t.start(); pctruncate = computeLQGMPTruncate(path, false); t.stop(); ttruncate += t.interval_mS();
			row << pctruncate << " ";

			t.start(); computeQuality(path, false, true, false, pclqgmp, pcboole); t.stop(); tlqgmp += t.interval_mS();
			row << pclqgmp << " ";

			t.start(); computeQuality(path, false, false, true, pclqgmp, pcboole); t.stop(); tboole += t.interval_mS();
			row << pcboole;
			results << row.str() << std::endl;

			etrunc += fabs(pctruncate - pcsampling);
			elqgmp += fabs(pclqgmp - pcsampling);
			eboole += fabs(pcboole - pcsampling);

		} catch (const std::runtime_error& e) {
			// numerical failure in this plan (see README): record it and continue
			results << "nan nan nan nan" << std::endl;
			++failed;
			std::cout << p << "(" << e.what() << ") " << std::flush;
			continue;
		}
		std::cout << p << " " << std::flush;
	}
	std::cout << std::endl;

	int np = (int)paths.size() - failed;
	if (failed) std::cout << failed << " plan(s) failed with NaN and are excluded from the averages" << std::endl;
	if (np <= 0) return;
	std::cout << std::setprecision(4);
	std::cout << "Plans: " << np << "  (results in " << outFile << ")" << std::endl;
	std::cout << "Mean |error| vs Monte Carlo:  truncation " << etrunc/np << "  LQG-MP " << elqgmp/np << "  Boole " << eboole/np << std::endl;
	std::cout << "Mean time per plan (ms):  truncation " << ttruncate/np << "  Monte Carlo " << tsampling/np
	          << "  LQG-MP " << tlqgmp/np << "  Boole " << tboole/np << std::endl;
}

void generatePlans(const std::string& file, int num)
{
	std::ofstream frrt(file.c_str(), std::ios::out);
	for(int i = 0; i < num; ++i) {
		rrt(frrt);
		std::cout << i << " " << std::flush;
	}
	std::cout << std::endl << "Written " << num << " plans to " << file << std::endl;
}

//*****************************************************************************

static void usage() {
	std::cout <<
		"Usage: lqgmp3d <command> [options]\n"
		"Commands:\n"
		"  test    compare all estimators on one plan          (paper Fig. 4a)\n"
		"  mc      Monte Carlo convergence experiment           (paper Fig. 4c)\n"
		"  stats   all estimators on a set of plans             (paper Sec. V-C)\n"
		"  rrt     generate random nominal plans with an RRT\n"
		"Options:\n"
		"  --path FILE       plan file for test/mc               (default needleTest.txt)\n"
		"  --paths FILE      plan file for stats/rrt             (default needlePathX.txt)\n"
		"  --env FILE        obstacle polygons                   (default env3.txt)\n"
		"  --num N           number of plans for stats/rrt       (default: all / 1)\n"
		"  --samples N       Monte Carlo samples                 (default: test 100000, stats 2500)\n"
		"  --runs N          repetitions per sample size for mc  (default 100)\n"
		"  --out DIR         test: write CSV files for scripts/plot_3d.py\n"
		"  --results FILE    output of stats/mc                  (default results.txt / mc-needle.txt)\n"
		"  --seed S          random seed                         (default: time based)\n";
}

int main(int argc, char** argv)
{
	if (argc < 2) { usage(); return 1; }
	std::string cmd = argv[1];
	std::string pathFile = "needleTest.txt", pathsFile = "needlePathX.txt", envFile = "env3.txt", results;
	int num = -1, samples = -1, runs = 100;
	unsigned long long seed = (unsigned long long)time(NULL);

	for (int i = 2; i < argc; ++i) {
		std::string a = argv[i];
		std::string next = (i + 1 < argc) ? argv[i+1] : "";
		if (a == "--path") { pathFile = next; ++i; }
		else if (a == "--paths") { pathsFile = next; ++i; }
		else if (a == "--env") { envFile = next; ++i; }
		else if (a == "--num") { num = atoi(next.c_str()); ++i; }
		else if (a == "--samples") { samples = atoi(next.c_str()); ++i; }
		else if (a == "--runs") { runs = atoi(next.c_str()); ++i; }
		else if (a == "--out") { outDir = next; ++i; }
		else if (a == "--results") { results = next; ++i; }
		else if (a == "--seed") { seed = strtoull(next.c_str(), NULL, 10); ++i; }
		else if (a == "-h" || a == "--help") { usage(); return 0; }
		else { std::cerr << "Unknown option " << a << std::endl; usage(); return 1; }
	}
	seedRng(seed);

	initEnvironment(envFile);

	try {
	if (cmd == "test") {
		testPlan(pathFile, samples > 0 ? samples : 100000);
	} else if (cmd == "mc") {
		mcConvergence(pathFile, runs, results.empty() ? "mc-needle.txt" : results);
	} else if (cmd == "stats") {
		generateStats(pathsFile, num, samples > 0 ? samples : 2500, results.empty() ? "results.txt" : results);
	} else if (cmd == "rrt") {
		generatePlans(pathsFile, num > 0 ? num : 1);
	} else {
		usage();
		return 1;
	}
	} catch (const std::runtime_error& e) {
		std::cerr << "Error: " << e.what() << std::endl;
		return 1;
	}
	return 0;
}
