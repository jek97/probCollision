// Estimating probability of collision for a car-like robot (Patil, van den Berg, Alterovitz, ICRA 2012).
// Linux port of the original Visual Studio / Callisto program. See README.md in the repository root.

#include "common.h"

//*****************************************************************************
// Output of intermediate results for plotting (replaces Callisto drawing)

std::string outDir; // empty: no visualisation output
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

static void writeGaussians(const std::string& name, const std::vector<PathNode>& path,
                           const std::vector<Matrix<2*XDIM> >* mean, const std::vector<Matrix<2*XDIM, 2*XDIM> >& cov)
{
	std::ofstream f = openOut(name);
	f << "k,mx,my,sxx,sxy,syy\n";
	for (size_t k = 0; k < path.size(); ++k) {
		double mx = path[k].x[0], my = path[k].x[1];
		if (mean) { mx += (*mean)[k][0]; my += (*mean)[k][1]; }
		const Matrix<2*XDIM, 2*XDIM>& S = cov[k];
		f << k << "," << mx << "," << my << "," << S(0,0) << "," << S(0,1) << "," << S(1,1) << "\n";
	}
}

static void writeEnvironment() {
	std::ofstream f = openOut("obstacles.csv");
	f << "id,x,y\n";
	for (size_t i = 0; i < world.obstacles.size(); ++i) {
		for (size_t j = 0; j < world.obstacles[i].v.size(); ++j) {
			f << i << "," << world.obstacles[i].v[j].x << "," << world.obstacles[i].v[j].y << "\n";
		}
	}
	std::ofstream g = openOut("nominal.csv");
	g << "goal_x,goal_y,goal_r\n" << goal[0] << "," << goal[1] << "," << goalRadius << "\n";
}

//*****************************************************************************

double probSuccessBoole(const Matrix<SDIM>& x, const Matrix<SDIM, SDIM>& S, std::vector<std::pair<Matrix<SDIM>, double> >& cvx)
{
	double pb = 0.0;
	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		Matrix<SDIM>& a = cvx[i].first;
		double b = cvx[i].second;
		pb += (1.0 - cdf((b - tr(~a*x))/(sqrt(tr(~a*S*a)))));
	}
	return (1.0 - pb);
}

double probSuccess(const Matrix<SDIM>& x, const Matrix<SDIM, SDIM>& S, std::vector<std::pair<Matrix<SDIM>, double> >& cvx)
{
	double ps = 1.0;
	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		Matrix<SDIM>& a = cvx[i].first;
		double b = cvx[i].second;
		ps *= cdf((b - tr(~a*x))/(sqrt(tr(~a*S*a))));
	}
	return ps;
}

// Truncates the joint distribution N(x, S) of (true state deviation, estimate) against the
// linear constraints cvx (paper Sec. III-C). Returns the probability of the stage being
// collision free, and the (order-independent) shifts of mean and covariance.
double lqgmpTruncation(const Matrix<2*XDIM>& x, const Matrix<2*XDIM, 2*XDIM>& S, Matrix<2*XDIM>& xDelta,
					   Matrix<2*XDIM, 2*XDIM>& SDelta, std::vector<std::pair<Matrix<SDIM>, double> >& cvx)
{
	// initialize variables
	double yMean, yVar, yNewMean, yNewVar;
	Matrix<2*XDIM> xyCovar, L;
	xDelta.reset();
	SDelta.reset();

	double ps = 1.0;

	int ncvx = (int)cvx.size();
	for(int i = 0; i < ncvx; ++i) {
		// get the constraint i, representing a wall "free side: aᵀp ≤ b"
		std::pair<Matrix<SDIM>, double>& c = cvx[i];

		// add constraint to the constraint vector p, a
		Matrix<2*XDIM> A;
		A.reset();
		A.insert<SDIM,1>(0,0,c.first);

		// add constraint offset b
		double B = c.second;

		// project robot state gaussian on the wall normal obtaining a new 1D gaussian
		yMean = tr(~A*x);
		yVar = tr(~A*S*A);

		// truncate the 1D gaussian obtsinaing the collision free part
		truncate(B, yMean, yVar, yNewMean, yNewVar);

		xyCovar = S*A;
		L = (xyCovar/yVar);

		double ratio1 = (yNewVar/yVar);
		double ratio2 = cdf((B - tr(~A*x))/(sqrt(tr(~A*S*A)))); // evaluate the probability of being on the free side of the obstacle

		// carry the 1D change back to the 8 dimensions (evaluate the shift of the state gaussian due to truncation)
		xDelta += L*(yNewMean - yMean);
		SDelta += ((ratio1 - 1.0)*yVar)*(L*~L);
		
		ps *= ratio2; // accumulate the collision free probability
	}

	checkNaN(xDelta);
	checkNaN(SDelta);

	return ps;
}

void preprocess(const std::vector<PathNode>& path)
{
	// given teh path as a collection of control input and nominal states reached (you can evaluate that from the dynamic model without noise)
	int l = (int) path.size();

	// clear the matrices
	A.clear(); B.clear(); V.clear(); H.clear(); W.clear(); L.clear(); K.clear(); y.clear(); R.clear();

	A.resize(l); // process matrix
	B.resize(l); // input matrix
	V.resize(l); // process noise matrix
	H.resize(l); // measurement matrix
	W.resize(l); // measurement noise matrix
	L.resize(l); // feedback matrix
	K.resize(l); // Kalman-gain matrix

	initMatrices(C, D, P0, M, N);

	// Evaluate Jacobians  A[k], B[k], V[k], H[k], W[k] are evaluated along the nominal plan. Convention: A[k] takes the state from stage k−1 to stage k
	for (int k = 1; k < l; ++k) {
		const Matrix<XDIM>& x = path[k-1].x;
		const Matrix<UDIM>& u = path[k-1].u;

		dfdx(x, u, A[k]);
		dfdu(x, u, B[k]);
		dfdm(x, u, V[k]);

		dhdx(x, u, H[k]);
		dhdn(x, u, W[k]);
	}

	// LQR:  Backward Riccati recursion that gives the feedback gains L[k] (u = u* + L·x̂).
	Matrix<XDIM, XDIM> S;
	S = C;
	L[l - 1] = zeros<UDIM, XDIM>();
	for (int k = l - 2; k >= 0; --k) {
		L[k] = -!(~B[k+1]*S*B[k+1] + D)*~B[k+1]*S*A[k+1];
		S = C + ~A[k+1]*S*A[k+1] + ~A[k+1]*S*B[k+1]*L[k];
	}

	// Kalman:  Forward recursion that gives K[k]. Because the model is linearized, the covariances don't depend on the actual measurements, so all gains can be computed before execution.
	Matrix<XDIM, XDIM> P;
	P = P0;
	K[0] = zeros<XDIM, ZDIM>();
	for (int k = 1; k < l; ++k) {
		P = A[k]*P*~A[k] + V[k]*M*~V[k];
		K[k] = P*~H[k]*!(H[k]*P*~H[k] + W[k]*N*~W[k]);
		P = (identity<XDIM>() - K[k]*H[k])*P;
	}
}

// Baselines on the unconditional a priori distributions: LQG-MP (chi-square of the number
// of standard deviations to the closest obstacle) and Boole's bound over the local convex region.
void computeQuality(const std::vector<PathNode>& path, bool vis, bool lqgmp, bool boole, double & pclqgmp, double& pcboole)
{
	int l = (int) path.size();

	preprocess(path);

	std::vector<Matrix<2*XDIM, 2*XDIM> > F(l);
	std::vector<Matrix<2*XDIM, UDIM+ZDIM> > G(l);

	R.resize(l);

	// Combination of LQR and Kalman
	Matrix<UDIM+ZDIM, UDIM+ZDIM> Q = zeros<UDIM+ZDIM, UDIM+ZDIM>();
	Q.insert(0,0, M); Q.insert(UDIM, UDIM, N);

	R[0].reset();
	R[0].insert(0,0,P0);

	for (int k = 1; k < l; ++k) {
		F[k].insert(0,0,     A[k]);           F[k].insert(0,XDIM,     B[k]*L[k-1]);
		F[k].insert(XDIM,0, K[k]*H[k]*A[k]); F[k].insert(XDIM,XDIM, A[k] + B[k]*L[k-1] - K[k]*H[k]*A[k]);

		G[k].insert(0,0,     V[k]);           G[k].insert(0,UDIM,     zeros<XDIM,ZDIM>());
		G[k].insert(XDIM,0, K[k]*H[k]*V[k]); G[k].insert(XDIM,UDIM, K[k]*W[k]);

		R[k] = F[k]*R[k-1]*~F[k] + G[k]*Q*~G[k];
	}

	if (lqgmp) {
		double quality = 1;
		for (int k = 0; k < l; ++k) {
			double conf = computeConfidence(path[k].x.subMatrix<SDIM,1>(0,0), R[k].subMatrix<SDIM,SDIM>(0,0));
			double prob = incompletegamma(0.5*SDIM, 0.5*conf*conf);
			quality *= prob;
		}
		pclqgmp = 1 - quality;
	}

	if (vis) {
		writeGaussians("uncond.csv", path, NULL, R);
	}

	if (boole) {
		double pb = 1.0;

		// for each time step
		for(int k = 0; k < l; ++k)
		{
			Matrix<XDIM> xk = path[k].x;
			Matrix<XDIM, XDIM> Sk = R[k].subMatrix<XDIM,XDIM>(0,0);

			std::vector<std::pair<Matrix<SDIM>, double> > cvx;
			btree->query(xk.subMatrix<SDIM,1>(0,0), Sk.subMatrix<SDIM,SDIM>(0,0), cvx);

			pb *= probSuccessBoole(xk.subMatrix<SDIM,1>(0,0), Sk.subMatrix<SDIM,SDIM>(0,0), cvx);
		}
		pcboole = (1.0-pb);
	}
}

// The paper's method: propagate the a priori distributions conditioned on the previous
// stages being collision free, truncating them against a local convex region at each stage.
double computeLQGMPTruncate(const std::vector<PathNode>& path, bool vis = false, double* time_ms = NULL)
{
	Timer t;
	t.start();

	// preprocess the path
	int l = (int) path.size();

	preprocess(path); // Jacobians A,B,V,H,W  +  gains L[k], K[k]

	std::vector<Matrix<2*XDIM, 2*XDIM> > F(l);
	std::vector<Matrix<2*XDIM, UDIM+ZDIM> > G(l);

	y.resize(l);
	R.resize(l);

	// Combination of LQR and Kalman
	// initializ the matrices to the right size
	Matrix<UDIM+ZDIM, UDIM+ZDIM> Q = zeros<UDIM+ZDIM, UDIM+ZDIM>();
	Q.insert(0,0, M); Q.insert(UDIM, UDIM, N); // covariance of the noise vector [m; n]

	y[0].reset();
	R[0].reset();
	R[0].insert(0,0,P0);

	Matrix<2*XDIM,1> ykm1;

	Matrix<2*XDIM> yDelta;
	Matrix<2*XDIM, 2*XDIM> RDelta;

	double ps = 1.0;

	// for every step of the plan
	for (int k = 1; k < l; ++k)
	{
		// Truncate
		// get the nominal state (column vector) and stuck it over itself in the vector ykm1
		ykm1.reset();
		ykm1.insert<XDIM,1>(0,0,path[k-1].x);
		ykm1.insert<XDIM,1>(XDIM,0,path[k-1].x);

		std::vector<std::pair<Matrix<SDIM>, double> > cvx;

		// check the free space around the mean position between nominal and estimate, obtaining the half plane aᵀp ≤ b of the walls within 3σ of the current distribution
		btree->query((ykm1 + y[k-1]).subMatrix<SDIM,1>(0,0), R[k-1].subMatrix<SDIM, SDIM>(0,0), cvx);

		// evaluate the coniditional probability of reaching state k-1 and that stage k-1 doesn't get into a collision and accumulate it in ps by multiplication,
		// also evaluate the gaussian shift obtained by removing the collision gaussian part (yDelta, RDelta)
		ps *= lqgmpTruncation((ykm1 + y[k-1]), R[k-1], yDelta, RDelta, cvx);

		// Recompute Jacobians: re-linearize around the new state with variance (different from the nominal one due to the shift) and recompute the jacobians
		Matrix<XDIM> x = (ykm1 + yDelta).subMatrix<XDIM,1>(0,0);
		Matrix<UDIM> u = path[k-1].u;

		dfdx(x, u, A[k]);
		dfdu(x, u, B[k]);
		dfdm(x, u, V[k]);

		dhdx(x, u, H[k]);
		dhdn(x, u, W[k]);

		// re evaluate the one-step closed-loop dynamics from stage k−1 to stage k: F, G due to the re-linearization
		F[k].insert(0,0,     A[k]); // how the true deviation evolves on its own
		F[k].insert(0,XDIM,     B[k]*L[k-1]);  // the controller acts on the estimate and moves the true state
		F[k].insert(XDIM,0, K[k]*H[k]*A[k]); // the measurement feeds the true state into the estimate
		F[k].insert(XDIM,XDIM, A[k] + B[k]*L[k-1] - K[k]*H[k]*A[k]); // the estimate's own prediction, corrected by the filter

		G[k].insert(0,0,     V[k]); G[k].insert(0,UDIM, zeros<XDIM,ZDIM>()); // motion noise hits the true state; sensor noise doesn't
		G[k].insert(XDIM,0, K[k]*H[k]*V[k]); G[k].insert(XDIM,UDIM, K[k]*W[k]); // both noises reach the estimate through the measurement

		// propagate the new state deviation y and variance R for the collision free part of the gaussian for the next iteration
		//  The result is the a priori distribution of stage k given that stages 0 … k−1 were collision-free
		y[k] = F[k]*(y[k-1] + yDelta);
		R[k] = F[k]*(R[k-1] + RDelta)*~F[k] + G[k]*Q*~G[k];
	}
	t.stop();
	if (time_ms) *time_ms = t.interval_mS();

	if (vis) {
		writeGaussians("cond.csv", path, &y, R);
		std::ofstream f = openOut("path.csv");
		f << "k,x,y\n";
		for (int i = 0; i < l; ++i) f << i << "," << path[i].x[0] << "," << path[i].x[1] << "\n";
	}

	return (1-ps); // return the probability that the path is collision free
}

// Monte Carlo ground truth: closed-loop simulation with LQR feedback and a Kalman filter.
double computePSSampling(const std::vector<PathNode>& path, int num_samples, bool vis = false)
{
	int l = (int) path.size();

	preprocess(path);

	// Simulate
	Matrix<XDIM> x_est;
	Matrix<XDIM> x_true;
	Matrix<UDIM> u;
	Matrix<UDIM> m;
	Matrix<XDIM> x_true_old;
	Matrix<ZDIM> n;
	Matrix<ZDIM> z;
	Matrix<XDIM, XDIM> P;

	int survivors = 0;

	std::ofstream fvis;
	if (vis) {
		fvis = openOut("mc_samples.csv");
		fvis << "sample,k,x,y,collided\n";
	}

	for (int s = 0; s < num_samples; ++s)
	{
		bool draw = vis && s < visSamples;

		P = P0;
		x_est = path[0].x;
		x_true = path[0].x + sampleGaussian(zeros<XDIM,1>(), P0);

		if (draw) fvis << s << ",0," << x_true[0] << "," << x_true[1] << ",0\n";

		bool collided = false;
		for (int k = 1; k < l; ++k)
		{
			u = path[k-1].u + L[k-1]*(x_est - path[k-1].x);
			m = sampleGaussian(zeros<UDIM,1>(), M);

			x_true_old = x_true;

			x_true = f(x_true, u, m);

			if (world.segmentCollides(x_true_old[0], x_true_old[1], x_true[0], x_true[1])) {
				collided = true;
				if (draw) fvis << s << "," << k << "," << x_true[0] << "," << x_true[1] << ",1\n";
				break;
			}
			if (draw) fvis << s << "," << k << "," << x_true[0] << "," << x_true[1] << ",0\n";

			// Jacobian around current estimate
			dfdx(x_est, u, A[k]);
			dfdm(x_est, u, V[k]);

			// Process update
			x_est = f(x_est, u, zeros<UDIM,1>());
			P = A[k]*P*~A[k] + V[k]*M*~V[k];

			// Measurement update
			n = sampleGaussian(zeros<ZDIM,1>(), N);
			z = H[k]*x_true + W[k]*n;

			K[k] = P*~H[k]*!(H[k]*P*~H[k] + W[k]*N*~W[k]);
			x_est = x_est + K[k] * (z - H[k]*x_est);
			P = (identity<XDIM>() - K[k]*H[k])*P;
		}
		if (!collided) ++survivors;
	}

	return 1.0 - ((double)survivors/(double)num_samples);
}

// Builds a random feasible plan from 'start' to the goal region and appends it to fptr.
bool rrt(std::ofstream & fptr)
{
	std::vector<RRTNode> rrtTree;

	RRTNode startNode;
	startNode.x = start;

	rrtTree.push_back(startNode);

	int maxIter = 5000;
	int iter = 0;

	while (iter < maxIter && tr(~(rrtTree.back().x.subMatrix<SDIM,1>(0,0) - goal) * (rrtTree.back().x.subMatrix<SDIM,1>(0,0) - goal)) > 0.25* goalRadius * goalRadius)
	{
		++iter;
		Matrix<XDIM> sample;
		for (int i = 0; i < XDIM; ++i) {
			sample[i] = uniform(x_min[i], x_max[i]);
		}

		if (world.pointCollides(sample[0], sample[1])) {
			continue;
		}

		int node = -1;
		double mindist = 9e99;
		for (int j = 0; j < (int) rrtTree.size(); ++j) {
			double ddist = tr(~(rrtTree[j].x - sample) * (rrtTree[j].x - sample));
			if (ddist < mindist) {
				mindist = ddist;
				node = j;
			}
		}
		if (node == -1) {
			continue;
		}

		Matrix<UDIM> input;
		for (int i = 0; i < UDIM; ++i) {
			input[i] = uniform() * (u_max[i] - u_min[i]) + u_min[i];
		}

		Matrix<XDIM> x_new = f(rrtTree[node].x, input, zeros<UDIM,1>());

		bool valid = true;
		for (int i = 0; i < XDIM; ++i) {
			if (x_new[i] < x_min[i] || x_new[i] > x_max[i]) {
				valid = false;
				break;
			}
		}
		if (!valid) {
			continue;
		}

		if (world.segmentCollides(rrtTree[node].x[0], rrtTree[node].x[1], x_new[0], x_new[1])) {
			continue;
		}

		RRTNode newnode;
		newnode.x = x_new;
		newnode.u = input;
		newnode.bp = node;

		rrtTree.push_back(newnode);
	}

	if (iter == maxIter) {
		return false;
	}

	std::deque<PathNode> path;

	int i = (int) rrtTree.size() - 1;
	PathNode node;
	node.x = rrtTree[i].x;
	node.u = zeros<UDIM, 1>();
	path.push_front(node);

	while (i != 0) {
		node.u = rrtTree[i].u;
		i = rrtTree[i].bp;
		node.x = rrtTree[i].x;

		path.push_front(node);
	}

	fptr << (int) path.size();
	for (int i = 0; i < (int) path.size(); ++i) {
		path[i].serialize(fptr);
	}
	fptr << std::endl;
	return true;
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
			deserializeMatrix(fptr, path[i].x);
			deserializeMatrix(fptr, path[i].u);
		}
		if (!fptr) break;
		paths.push_back(path);
	}
	return paths;
}

// Compares all estimators on one plan (paper Fig. 3a/3d).
void testPlan(const std::string& file, int samples)
{
	std::vector<std::vector<PathNode> > paths = readPaths(file, 1);
	if (paths.empty()) { std::cerr << "No path in " << file << std::endl; std::exit(1); }
	const std::vector<PathNode>& path = paths[0];
	bool vis = !outDir.empty();
	if (vis) writeEnvironment();

	double pctruncate = 0, pcsampling = 0, pclqgmp = 0, pcboole = 0, ttrunc = 0;

	pctruncate = computeLQGMPTruncate(path, vis, &ttrunc);
	Timer t; t.start();
	pcsampling = computePSSampling(path, samples, vis);
	t.stop();
	computeQuality(path, vis, true, true, pclqgmp, pcboole);

	std::cout << std::setprecision(6);
	std::cout << "Plan: " << file << " (" << path.size() << " stages)" << std::endl;
	std::cout << "  Monte Carlo (" << samples << " samples): " << pcsampling
	          << "   [" << t.interval_mS()/samples << " ms per sample]" << std::endl;
	std::cout << "  Truncation (paper method):  " << pctruncate << "   [" << ttrunc << " ms]" << std::endl;
	std::cout << "  LQG-MP:                     " << pclqgmp << std::endl;
	std::cout << "  Boole (unconditional):      " << pcboole << std::endl;
	if (vis) std::cout << "Plot data written to " << outDir << "/" << std::endl;
}

// Monte Carlo estimates with an increasing number of samples, 'runs' times each (paper Fig. 3c).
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
			double pcsampling = computePSSampling(path, ns[i], false);
			fptr2 << std::setprecision(10) << pcsampling << " ";
		}
		fptr2 << std::endl;
		t.stop();
		std::cout << "Finished processing " << ns[i] << " samples in " << t.interval_S() << " secs" << std::endl;
	}
	std::cout << "Written " << outFile << std::endl;
}

// All estimators on a set of plans; one line "truncate sampling lqgmp boole" per plan,
// the same column order as the original results.txt.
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

			t.start(); pctruncate = computeLQGMPTruncate(path, false); t.stop(); ttruncate += t.interval_mS();
			row << pctruncate << " ";

			t.start(); pcsampling = computePSSampling(path, samples, false); t.stop(); tsampling += t.interval_mS();
			row << pcsampling << " ";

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

void generatePlans(const std::string& file, int num, bool randomStart)
{
	std::ofstream frrt(file.c_str(), std::ios::out);
	int done = 0;
	while (done < num) {
		if (randomStart) {
			do {
				start[0] = -8.0 + uniform()*16.0; start[1] = 1.5 + uniform()*7.0; start[2] = (0.5+(uniform()*1.5))*M_PI; start[3] = 0.1;
			} while (world.pointCollides(start[0], start[1]));
		}
		if (rrt(frrt)) {
			++done;
			std::cout << done << " " << std::flush;
		}
	}
	std::cout << std::endl << "Written " << num << " plans to " << file << std::endl;
}

//*****************************************************************************

static void usage() {
	std::cout <<
		"Usage: lqgmp2d <command> [options]\n"
		"Commands:\n"
		"  test    compare all estimators on one plan          (paper Fig. 3a)\n"
		"  mc      Monte Carlo convergence experiment           (paper Fig. 3c)\n"
		"  stats   all estimators on a set of plans             (paper Sec. V-C)\n"
		"  rrt     generate random nominal plans with an RRT\n"
		"Options:\n"
		"  --path FILE       plan file for test/mc               (default carPath1.txt)\n"
		"  --paths FILE      plan file for stats/rrt             (default carPathX.txt)\n"
		"  --num N           number of plans for stats/rrt       (default: all / 1)\n"
		"  --samples N       Monte Carlo samples                 (default: test 100000, stats 10000)\n"
		"  --runs N          repetitions per sample size for mc  (default 100)\n"
		"  --out DIR         test: write CSV files for scripts/plot_2d.py\n"
		"  --results FILE    output of stats/mc                  (default results.txt / mc-car.txt)\n"
		"  --random-start    rrt: random start positions\n"
		"  --env 1|2         environment                         (default 1)\n"
		"  --dt T            time step                           (default 0.2; carPath6.txt uses 0.3)\n"
		"  --seed S          random seed                         (default: time based)\n";
}

int main(int argc, char** argv)
{
	if (argc < 2) { usage(); return 1; }
	std::string cmd = argv[1];
	std::string pathFile = "carPath1.txt", pathsFile = "carPathX.txt", results;
	int num = -1, samples = -1, runs = 100, env = 1;
	double dtOverride = -1;
	bool randomStart = false;
	unsigned long long seed = (unsigned long long)time(NULL);

	for (int i = 2; i < argc; ++i) {
		std::string a = argv[i];
		std::string next = (i + 1 < argc) ? argv[i+1] : "";
		if (a == "--path") { pathFile = next; ++i; }
		else if (a == "--paths") { pathsFile = next; ++i; }
		else if (a == "--num") { num = atoi(next.c_str()); ++i; }
		else if (a == "--samples") { samples = atoi(next.c_str()); ++i; }
		else if (a == "--runs") { runs = atoi(next.c_str()); ++i; }
		else if (a == "--out") { outDir = next; ++i; }
		else if (a == "--results") { results = next; ++i; }
		else if (a == "--env") { env = atoi(next.c_str()); ++i; }
		else if (a == "--dt") { dtOverride = atof(next.c_str()); ++i; }
		else if (a == "--seed") { seed = strtoull(next.c_str(), NULL, 10); ++i; }
		else if (a == "--random-start") { randomStart = true; }
		else if (a == "-h" || a == "--help") { usage(); return 0; }
		else { std::cerr << "Unknown option " << a << std::endl; usage(); return 1; }
	}
	seedRng(seed);

	if (env == 2) initEnvironment2(); else initEnvironment();
	if (dtOverride > 0) dt = dtOverride; // e.g. carPath6.txt was generated with dt = 0.3 (see car2D.h)

	try {
	if (cmd == "test") {
		testPlan(pathFile, samples > 0 ? samples : 100000);
	} else if (cmd == "mc") {
		mcConvergence(pathFile, runs, results.empty() ? "mc-car.txt" : results);
	} else if (cmd == "stats") {
		generateStats(pathsFile, num, samples > 0 ? samples : 10000, results.empty() ? "results.txt" : results);
	} else if (cmd == "rrt") {
		generatePlans(pathsFile, num > 0 ? num : 1, randomStart);
	} else {
		usage();
		cleanup();
		return 1;
	}
	} catch (const std::runtime_error& e) {
		std::cerr << "Error: " << e.what() << std::endl;
		cleanup();
		return 1;
	}

	cleanup();
	return 0;
}
