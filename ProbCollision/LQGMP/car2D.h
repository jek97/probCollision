#ifndef __CAR2D_H__
#define __CAR2D_H__

#define SDIM 2 // position (x, y)
#define XDIM 4 // state is (x, y, theta, v) (car-like robot)
#define UDIM 2 // control input (a, phi) where a is teh accelleration and phi the steering angle
#define ZDIM 3 // masurements 2 readings of the beacon's signal strenght and one reading of the velocity from teh speedometer

#define SAVEFILE "carPathX.txt"

int skip = 5;

Matrix<UDIM> u_min, u_max;
Matrix<XDIM> x_min, x_max;
Matrix<XDIM> start;
Matrix<SDIM> goal;
double goalRadius;
double dt;
double car_l;
double b1x, b1y, b2x, b2y;

bspTree2d * btree;
geom2::World world; // replaces the Callisto obstacle group

Matrix<XDIM> f(const Matrix<XDIM>& x, const Matrix<UDIM>& u, const Matrix<UDIM>& m) 
{
	// stochastic dynamics model obtaining the next state given the current one x, the control input u and the noise m. hardcoded for the robot type 
	Matrix<XDIM> x_new;
	x_new = x;
	x_new[0] += dt*x[3]*cos(x[2]);
	x_new[1] += dt*x[3]*sin(x[2]);
	x_new[2] += dt*x[3]*tan(u[1] + m[1])/car_l;
	x_new[3] += dt*(u[0] + m[0]);
	return x_new;
}

void dfdx(const Matrix<XDIM>& x, const Matrix<UDIM>& u, Matrix<XDIM, XDIM>& J) {
	// jacobian of the robot model respect the state
	J(0,0) = 1; J(0,1) = 0; J(0,2) = -dt*x[3]*sin(x[2]); J(0,3) = dt*cos(x[2]);       
	J(1,0) = 0; J(1,1) = 1; J(1,2) = dt*x[3]*cos(x[2]);  J(1,3) = dt*sin(x[2]);       
	J(2,0) = 0; J(2,1) = 0; J(2,2) = 1;                  J(2,3) = dt*tan(u[1])/car_l; 
	J(3,0) = 0; J(3,1) = 0; J(3,2) = 0;                  J(3,3) = 1;                           
}

void dfdu(const Matrix<XDIM>& x, const Matrix<UDIM>& u, Matrix<XDIM, UDIM>& J) {
	// jacobian of the robot model respect the control input
	J(0,0) = 0;  J(0,1) = 0;
	J(1,0) = 0;  J(1,1) = 0;
	J(2,0) = 0;  J(2,1) = dt*x[3]*(1+tan(u[1])*tan(u[1]))/car_l;
	J(3,0) = dt; J(3,1) = 0;
}

void dfdm(const Matrix<XDIM>& x, const Matrix<UDIM>& u, Matrix<XDIM, UDIM>& J) {
	// jacobian of the robot model respect the noise
	J(0,0) = 0;  J(0,1) = 0;
	J(1,0) = 0;  J(1,1) = 0;
	J(2,0) = 0;  J(2,1) = dt*x[3]*(1+tan(u[1])*tan(u[1]))/car_l;
	J(3,0) = dt; J(3,1) = 0;
}

// True measurement model (paper Sec. V-A): two beacon signal strengths that decay
// quadratically with distance, plus the speed. dhdx below is its Jacobian.
// (The original code only had the Jacobian; see the Monte Carlo fix.)
Matrix<ZDIM> h(const Matrix<XDIM>& x, const Matrix<ZDIM>& n) {
	// stochastic measurement model
	Matrix<ZDIM> z;
	z[0] = 1.0/(sqr(x[0] - b1x) + sqr(x[1] - b1y) + 1.0) + n[0];
	z[1] = 1.0/(sqr(x[0] - b2x) + sqr(x[1] - b2y) + 1.0) + n[1];
	z[2] = x[3] + n[2];
	return z;
}

void dhdx(const Matrix<XDIM>& x, const Matrix<UDIM>& u, Matrix<ZDIM, XDIM>& J) {
	// jacobian of the measurement model respect the state
	//J(0,0) = 1; J(0,1) = 0; J(0,2) = 0; J(0,3) = 0;
	//J(1,0) = 0; J(1,1) = 1; J(1,2) = 0; J(1,3) = 0;
	
	double b1 = 1.0/(sqr(sqr(x[0] - b1x) + sqr(x[1] - b1y) + 1.0));
	double b2 = 1.0/(sqr(sqr(x[0] - b2x) + sqr(x[1] - b2y) + 1.0));

	J(0,0) = -2.0*(x[0] - b1x)*b1; J(0,1) = -2.0*(x[1] - b1y)*b1; J(0,2) = 0; J(0,3) = 0;
	J(1,0) = -2.0*(x[0] - b2x)*b2; J(1,1) = -2.0*(x[1] - b2y)*b2; J(1,2) = 0; J(1,3) = 0;
	J(2,0) = 0; J(2,1) = 0; J(2,2) = 0; J(2,3) = 1;
}

void dhdn(const Matrix<XDIM>& x, const Matrix<UDIM>& u, Matrix<ZDIM, ZDIM>& J) {
	// jacobian of the measurement model respect the noise
	J = identity<ZDIM>();
}

void initMatrices(Matrix<XDIM, XDIM>& C, Matrix<UDIM, UDIM>& D, Matrix<XDIM, XDIM>& P0, Matrix<UDIM, UDIM>& M, Matrix<ZDIM, ZDIM>& N)
{
	// Initialization
	// controller gains used by the controller in the feedback control, they will be turned in Lt (eq. 7) by preprocess() method.
	C = identity<XDIM>();
	D = identity<UDIM>();

	//P0 = identity<XDIM>() * sqr(0.075);
	//M = identity<UDIM>() * sqr(0.05);
	//N = identity<ZDIM>() * sqr(0.05);

	P0 = identity<XDIM>() * sqr(0.075); // initial uncertainty
	M = identity<UDIM>() * sqr(0.015); // motion noise
	N = identity<ZDIM>() * sqr(0.01); // sensor noise
}

void initEnvironment() 
{
	//start[0] = -7.5; start[1] = -7.5; start[2] = M_PI*0.25; start[3] = 0.1;
	//goal[0] = 7.5; goal[1] = 7.5;

	//start[0] = 5.5; start[1] = 7.5; start[2] = M_PI*1.5; start[3] = 0.1;
	//start[0] = 2.5; start[1] = -3.5; start[2] = M_PI*0.5; start[3] = 0.1;
	
	start[0] = 7.5; start[1] = 3.5; start[2] = M_PI*0.75; start[3] = 0.1; // starting state
	goal[0] = -7.5; goal[1] = -7.5; // goal state
	
	goalRadius = 1; // aproximation to reach teh goal

	// carPath1.txt
	dt = 0.2; // frequency of the system

	// carPath6.txt
	//dt = 0.3;

	car_l = 1; // car wheel base (distance between the axles) in the direction of motion, used in the robot model dynamic

	//x_min[0] = -10; x_min[1] = -10; x_min[2] = -0.75*M_PI; x_min[3] = 0;
	//x_max[0] = 10;  x_max[1] = 10;  x_max[2] = 1.25*M_PI;  x_max[3] = 2;

	// state boundary
	x_min[0] = -10; x_min[1] = -10; x_min[2] = 0.0*M_PI; x_min[3] = 0;
	x_max[0] = 10;  x_max[1] = 10;  x_max[2] = 2.0*M_PI;  x_max[3] = 2;

	// control input boundary
	u_min[0] = -0.5; u_min[1] = -M_PI/4; 
	u_max[0] = 0.5;  u_max[1] = M_PI/4;

	// beacons position 
	b1x = -7.5; b1y = 4.5;
	b2x = 4.5; b2y = -7.5;

	// Obstacles (CAL_CreateBox in the original): used for Monte Carlo / RRT collision checks
	// and the LQG-MP clearance. The BSP edges below describe the same free-space boundary.
	// First map representation in boxes (used by the LQG-MP baseline, Monte Carlo ground truth and RRT planner)
	world.addBox(21.0, 1.0, 0.0, -10.0);
	world.addBox(1.0, 21.0, -10.0, 0.0);
	world.addBox(1.0, 21.0, 10.0, 0.0);
	world.addBox(21.0, 1.0, 0.0, 10.0);

	world.addBox(3.0, 5.0, -9.0, -3.0);
	world.addBox(6.0, 5.0, 7.0, -3.0);
	world.addBox(5.0, 6.0, -3.0, 7.0);
	world.addBox(5.0, 3.0, -3.0, -9.0);

	world.addBox(5.0, 5.0, -3.0, -3.0);

	// Second map representation in vertices and edges (used by the truncation method and boole baseline)
	// init BSP tree
	btree = new bspTree2d();
	bspNode2d * root = btree->getRoot();

	int v[24];

	v[0] = btree->addVertex(-9.5, -9.5);
	v[1] = btree->addVertex(-5.5, -9.5);
	v[2] = btree->addVertex(-5.5, -7.5);
	v[3] = btree->addVertex(-0.5, -7.5);
	v[4] = btree->addVertex(-0.5, -9.5);
	v[5] = btree->addVertex(9.5, -9.5);
	v[6] = btree->addVertex(9.5, -5.5);
	//v[7] = btree->addVertex(7.5, -5.5);
	//v[8] = btree->addVertex(7.5, -0.5);

	v[7] = btree->addVertex(4.0, -5.5);
	v[8] = btree->addVertex(4.0, -0.5);
	
	v[9] = btree->addVertex(9.5, -0.5);
	v[10] = btree->addVertex(9.5, 9.5);
	v[11] = btree->addVertex(-0.5, 9.5);
	//v[12] = btree->addVertex(-0.5, 7.5);
	//v[13] = btree->addVertex(-5.5, 7.5);
	
	v[12] = btree->addVertex(-0.5, 4.0);
	v[13] = btree->addVertex(-5.5, 4.0);
	
	v[14] = btree->addVertex(-5.5, 9.5);
	v[15] = btree->addVertex(-9.5, 9.5);
	v[16] = btree->addVertex(-9.5, -0.5);
	v[17] = btree->addVertex(-7.5, -0.5);
	v[18] = btree->addVertex(-7.5, -5.5);
	v[19] = btree->addVertex(-9.5, -5.5);

	v[20] = btree->addVertex(-5.5, -5.5);
	v[21] = btree->addVertex(-5.5, -0.5);
	v[22] = btree->addVertex(-0.5, -0.5);
	v[23] = btree->addVertex(-0.5, -5.5);

	int p = 0;
	bspEdge2d * e;
	for(int i = 0; i < 19; ++i) {
		e = new bspEdge2d(btree, v[i], v[i+1]); p = btree->addEdge(e); root->addEdge(p);
	}
	e = new bspEdge2d(btree, v[19], v[0]); p = btree->addEdge(e); root->addEdge(p);
	for(int i = 20; i < 23; ++i) {
		e = new bspEdge2d(btree, v[i], v[i+1]); p = btree->addEdge(e); root->addEdge(p); 
	}
	e = new bspEdge2d(btree, v[23], v[20]); p = btree->addEdge(e); root->addEdge(p); 

	/*
	int ne = btree->getNumEdges();
	for(int i = 0; i < ne; ++i) 
	{
		bspEdge2d* e = btree->getEdge(i);
		Vector2d* mid = e->getMidPt();
		Vector2d* dv = e->getDirVec();

		int obj;
	}
	*/

	root->computeBarycenter();
	btree->build(root);

	std::cout << "Done constructing bsp tree" << std::endl;
	//btree->traverse();
}

void initEnvironment2() 
{
	start[0] = -8.25; start[1] = 0.0; start[2] = M_PI*0.0; start[3] = 0.1;
	goal[0] = 8.25; goal[1] = 0.0;
	goalRadius = 1;
	dt = 1.0;

	// car length
	car_l = 1;

	x_min[0] = -10; x_min[1] = -10; x_min[2] = -0.75*M_PI; x_min[3] = 0;
	x_max[0] = 10;  x_max[1] = 10;  x_max[2] = 1.25*M_PI;  x_max[3] = 2;

	u_min[0] = -0.5; u_min[1] = -M_PI/4;
	u_max[0] = 0.5;  u_max[1] = M_PI/4;

		

	world.addBox(21.0, 1.0, 0.0, -10.0);
	world.addBox(1.0, 21.0, -10.0, 0.0);
	world.addBox(1.0, 21.0, 10.0, 0.0);
	world.addBox(21.0, 1.0, 0.0, 10.0);

	world.addBox(14.0, 6.0, 0.0, 4.0);
	world.addBox(14.0, 6.0, 0.0, -4.0);

	// init BSP tree
	btree = new bspTree2d();
	bspNode2d * root = btree->getRoot();

	int v[12];

	v[0] = btree->addVertex(-9.5, -9.5);
	v[1] = btree->addVertex(9.5, -9.5);
	v[2] = btree->addVertex(9.5, 9.5);
	v[3] = btree->addVertex(-9.5, 9.5);

	v[4] = btree->addVertex(-7.0, 1.0);
	v[5] = btree->addVertex(-7.0, 7.0);
	v[6] = btree->addVertex(7.0, 7.0);
	v[7] = btree->addVertex(7.0, 1.0);
	
	v[8] = btree->addVertex(-7.0, -1.0);
	v[9] = btree->addVertex(7.0, -1.0);
	v[10] = btree->addVertex(7.0, -7.0);
	v[11] = btree->addVertex(-7.0, -7.0);

	int p = 0;
	bspEdge2d * e;
	for(int i = 0; i < 3; ++i) {
		e = new bspEdge2d(btree, v[i], v[i+1]); p = btree->addEdge(e); root->addEdge(p); 
	}
	e = new bspEdge2d(btree, v[3], v[0]); p = btree->addEdge(e); root->addEdge(p); 
	for(int i = 4; i < 7; ++i) {
		e = new bspEdge2d(btree, v[i], v[i+1]); p = btree->addEdge(e); root->addEdge(p); 
	}
	e = new bspEdge2d(btree, v[7], v[4]); p = btree->addEdge(e); root->addEdge(p); 
	for(int i = 8; i < 11; ++i) {
		e = new bspEdge2d(btree, v[i], v[i+1]); p = btree->addEdge(e); root->addEdge(p); 
	}
	e = new bspEdge2d(btree, v[11], v[8]); p = btree->addEdge(e); root->addEdge(p); 
	
	
	root->computeBarycenter();
	btree->build(root);

	std::cout << "Done constructing bsp tree" << std::endl;
}

void cleanup() {
	delete btree;
}

#endif