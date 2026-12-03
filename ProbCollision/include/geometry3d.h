#ifndef __GEOMETRY3D_H__
#define __GEOMETRY3D_H__

// Minimal 3D collision / distance queries over convex planar polygons that replace
// the Callisto calls used by the needle experiment:
//   CAL_CheckLineCollision -> World3d::segmentCollides
//   CAL_GetClosestPairs    -> World3d::closestPairs (environment transformed by T)

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace geom3 {

struct Vec {
	double x, y, z;
	Vec(double px = 0, double py = 0, double pz = 0) : x(px), y(py), z(pz) {}
};

inline Vec operator+(const Vec& a, const Vec& b) { return Vec(a.x + b.x, a.y + b.y, a.z + b.z); }
inline Vec operator-(const Vec& a, const Vec& b) { return Vec(a.x - b.x, a.y - b.y, a.z - b.z); }
inline Vec operator*(double s, const Vec& a) { return Vec(s*a.x, s*a.y, s*a.z); }
inline double dot(const Vec& a, const Vec& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec cross(const Vec& a, const Vec& b) {
	return Vec(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
inline double norm(const Vec& a) { return std::sqrt(dot(a, a)); }

inline Vec closestOnSegment(const Vec& a, const Vec& b, const Vec& p) {
	Vec ab = b - a;
	double len2 = dot(ab, ab);
	double t = (len2 > 0) ? dot(p - a, ab) / len2 : 0.0;
	t = std::max(0.0, std::min(1.0, t));
	return a + t*ab;
}

// Convex planar polygon. Also works for degenerate polygons with 1 or 2 vertices
// (a point or a segment), which appear after clipping.
struct Polygon {
	std::vector<Vec> v;

	// Newell normal (not normalized); zero for degenerate polygons
	Vec normal() const {
		Vec n;
		int m = (int)v.size();
		for (int i = 0; i < m; ++i) {
			const Vec& a = v[i];
			const Vec& b = v[(i+1)%m];
			n.x += (a.y - b.y)*(a.z + b.z);
			n.y += (a.z - b.z)*(a.x + b.x);
			n.z += (a.x - b.x)*(a.y + b.y);
		}
		return n;
	}

	// Is q (assumed to lie in the polygon plane) inside the polygon?
	bool containsCoplanar(const Vec& q, const Vec& n) const {
		int m = (int)v.size();
		for (int i = 0; i < m; ++i) {
			if (dot(cross(v[(i+1)%m] - v[i], q - v[i]), n) < -1e-12) return false;
		}
		return true;
	}

	Vec closestPoint(const Vec& p) const {
		int m = (int)v.size();
		if (m == 1) return v[0];
		if (m >= 3) {
			Vec n = normal();
			double nn = norm(n);
			if (nn > 1e-12) {
				n = (1.0/nn)*n;
				Vec q = p - dot(p - v[0], n)*n;
				if (containsCoplanar(q, n)) return q;
			}
		}
		Vec best = v[0];
		double bestd = std::numeric_limits<double>::max();
		for (int i = 0; i < m; ++i) {
			Vec c = closestOnSegment(v[i], v[(i+1)%m], p);
			double d = dot(p - c, p - c);
			if (d < bestd) { bestd = d; best = c; }
		}
		return best;
	}

	bool intersectsSegment(const Vec& a, const Vec& b) const {
		if (v.size() < 3) return false;
		Vec n = normal();
		double nn = norm(n);
		if (nn < 1e-12) return false;
		n = (1.0/nn)*n;
		double da = dot(a - v[0], n), db = dot(b - v[0], n);
		if ((da > 0 && db > 0) || (da < 0 && db < 0)) return false;
		if (da == db) return false; // segment lies in the plane: measure-zero event, ignored
		double t = da / (da - db);
		Vec q = a + t*(b - a);
		return containsCoplanar(q, n);
	}
};

struct ClosestPair {
	double distance;
	int objID;   // index of the polygon
	Vec p0;      // the query point (transformed)
	Vec p1;      // closest point on the polygon (transformed)
	bool operator<(const ClosestPair& o) const { return distance < o.distance; }
};

class World {
public:
	std::vector<Polygon> obstacles;

	bool segmentCollides(const Vec& a, const Vec& b) const {
		for (size_t i = 0; i < obstacles.size(); ++i) if (obstacles[i].intersectsSegment(a, b)) return true;
		return false;
	}

	// Closest points between T*p and every obstacle transformed by T (row-major 3x3),
	// sorted by increasing distance, like CAL_GetClosestPairs on the scaled environment.
	std::vector<ClosestPair> closestPairs(const double T[9], const Vec& p) const {
		std::vector<ClosestPair> res;
		Vec tp = apply(T, p);
		for (size_t i = 0; i < obstacles.size(); ++i) {
			Polygon q;
			for (size_t j = 0; j < obstacles[i].v.size(); ++j) q.v.push_back(apply(T, obstacles[i].v[j]));
			ClosestPair cp;
			cp.p0 = tp;
			cp.p1 = q.closestPoint(tp);
			cp.distance = norm(cp.p1 - tp);
			cp.objID = (int)i;
			res.push_back(cp);
		}
		std::stable_sort(res.begin(), res.end());
		return res;
	}

	static Vec apply(const double T[9], const Vec& p) {
		return Vec(T[0]*p.x + T[1]*p.y + T[2]*p.z,
		           T[3]*p.x + T[4]*p.y + T[5]*p.z,
		           T[6]*p.x + T[7]*p.y + T[8]*p.z);
	}
};

} // namespace geom3

#endif
