#ifndef __GEOMETRY2D_H__
#define __GEOMETRY2D_H__

// Minimal 2D collision / distance queries that replace the Callisto library
// calls used by the original code:
//   CAL_CheckLineCollision   -> World2d::segmentCollides
//   CAL_CheckPointCollision  -> World2d::pointCollides
//   CAL_GetClosestPairs (after scaling/rotating the environment by T)
//                            -> World2d::transformedClearance
// Obstacles are convex polygons (the original environments only use boxes).

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace geom2 {

struct Vec { double x, y; Vec(double px = 0, double py = 0) : x(px), y(py) {} };

inline Vec operator+(const Vec& a, const Vec& b) { return Vec(a.x + b.x, a.y + b.y); }
inline Vec operator-(const Vec& a, const Vec& b) { return Vec(a.x - b.x, a.y - b.y); }
inline Vec operator*(double s, const Vec& a) { return Vec(s*a.x, s*a.y); }
inline double dot(const Vec& a, const Vec& b) { return a.x*b.x + a.y*b.y; }
inline double cross(const Vec& a, const Vec& b) { return a.x*b.y - a.y*b.x; }

// Closest point to p on segment [a,b]
inline Vec closestOnSegment(const Vec& a, const Vec& b, const Vec& p) {
	Vec ab = b - a;
	double len2 = dot(ab, ab);
	double t = (len2 > 0) ? dot(p - a, ab) / len2 : 0.0;
	t = std::max(0.0, std::min(1.0, t));
	return a + t*ab;
}

inline int orient(const Vec& a, const Vec& b, const Vec& c) {
	double v = cross(b - a, c - a);
	const double eps = 1e-12;
	return (v > eps) ? 1 : ((v < -eps) ? -1 : 0);
}

inline bool onSegment(const Vec& a, const Vec& b, const Vec& p) {
	return std::min(a.x, b.x) - 1e-12 <= p.x && p.x <= std::max(a.x, b.x) + 1e-12 &&
	       std::min(a.y, b.y) - 1e-12 <= p.y && p.y <= std::max(a.y, b.y) + 1e-12;
}

// Segments [p1,p2] and [q1,q2] intersect (touching counts)
inline bool segmentsIntersect(const Vec& p1, const Vec& p2, const Vec& q1, const Vec& q2) {
	int o1 = orient(p1, p2, q1), o2 = orient(p1, p2, q2);
	int o3 = orient(q1, q2, p1), o4 = orient(q1, q2, p2);
	if (o1 != o2 && o3 != o4) return true;
	if (o1 == 0 && onSegment(p1, p2, q1)) return true;
	if (o2 == 0 && onSegment(p1, p2, q2)) return true;
	if (o3 == 0 && onSegment(q1, q2, p1)) return true;
	if (o4 == 0 && onSegment(q1, q2, p2)) return true;
	return false;
}

struct Polygon {
	std::vector<Vec> v; // convex, any orientation

	// point inside or on the boundary
	bool contains(const Vec& p) const {
		int n = (int)v.size(), sign = 0;
		for (int i = 0; i < n; ++i) {
			int o = orient(v[i], v[(i+1)%n], p);
			if (o == 0) continue;
			if (sign == 0) sign = o;
			else if (o != sign) return false;
		}
		return true;
	}

	bool intersectsSegment(const Vec& a, const Vec& b) const {
		if (contains(a) || contains(b)) return true;
		int n = (int)v.size();
		for (int i = 0; i < n; ++i) {
			if (segmentsIntersect(a, b, v[i], v[(i+1)%n])) return true;
		}
		return false;
	}

	double distance(const Vec& p) const {
		if (contains(p)) return 0.0;
		double best = std::numeric_limits<double>::max();
		int n = (int)v.size();
		for (int i = 0; i < n; ++i) {
			Vec c = closestOnSegment(v[i], v[(i+1)%n], p);
			best = std::min(best, std::sqrt(dot(p - c, p - c)));
		}
		return best;
	}
};

class World {
public:
	std::vector<Polygon> obstacles;

	// Axis-aligned box with the same arguments as CAL_CreateBox (xsize, ysize, x, y)
	void addBox(double w, double h, double cx, double cy) {
		Polygon p;
		p.v.push_back(Vec(cx - 0.5*w, cy - 0.5*h));
		p.v.push_back(Vec(cx + 0.5*w, cy - 0.5*h));
		p.v.push_back(Vec(cx + 0.5*w, cy + 0.5*h));
		p.v.push_back(Vec(cx - 0.5*w, cy + 0.5*h));
		obstacles.push_back(p);
	}

	bool pointCollides(double x, double y) const {
		Vec p(x, y);
		for (size_t i = 0; i < obstacles.size(); ++i) if (obstacles[i].contains(p)) return true;
		return false;
	}

	bool segmentCollides(double x0, double y0, double x1, double y1) const {
		Vec a(x0, y0), b(x1, y1);
		for (size_t i = 0; i < obstacles.size(); ++i) if (obstacles[i].intersectsSegment(a, b)) return true;
		return false;
	}

	// Distance between point T*p and the obstacles transformed by the linear map T
	// (row-major 2x2). Used by LQG-MP: with T = Sigma^{-1/2} this is the number of
	// standard deviations the position distribution can grow before hitting an obstacle.
	double transformedClearance(const double T[4], double px, double py) const {
		Vec tp(T[0]*px + T[1]*py, T[2]*px + T[3]*py);
		double best = std::numeric_limits<double>::max();
		for (size_t i = 0; i < obstacles.size(); ++i) {
			Polygon q;
			for (size_t j = 0; j < obstacles[i].v.size(); ++j) {
				const Vec& w = obstacles[i].v[j];
				q.v.push_back(Vec(T[0]*w.x + T[1]*w.y, T[2]*w.x + T[3]*w.y));
			}
			best = std::min(best, q.distance(tp));
		}
		return best;
	}
};

} // namespace geom2

#endif
