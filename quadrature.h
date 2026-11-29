#pragma once
#include <Eigen/Dense>
#include <vector>
#include <cmath>

struct Quads 
{
	std::vector<Eigen::Vector2d> coordinates;
	std::vector<double> weights;
};

inline Quads gauss_order_0(int nsd)
{
	Quads q;  
	if (nsd == 1)
	{
		q.coordinates = { Eigen::Vector2d{ 0.0, 0.0 } };
		q.weights = { 2.0 };
		return q;
	}
	else
	{
		q.coordinates = { Eigen::Vector2d{ 0.0, 0.0 } };
		q.weights = { 4.0 };
		return q;
	}
}

inline Quads gauss_order_1(int nsd)
{
	Quads q;  
	double s = sqrt(1.0 / 3.0);
	if (nsd == 1)
	{
		q.coordinates = { Eigen::Vector2d{ -s, 0.0}, Eigen::Vector2d{ s, 0.0} };
		q.weights = { 1.0, 1.0 };
		return q;
	}
	else
	{
		q.coordinates = { 
			Eigen::Vector2d{ -s, -s }, Eigen::Vector2d{ s, -s },
			Eigen::Vector2d{ s, s },  Eigen::Vector2d{ -s, s } };
		q.weights = { 1.0, 1.0, 1.0, 1.0 };
		return q;
	}
}

inline Quads gauss_order_2()
{
	Quads q;
	double s = sqrt(3.0 / 5.0);
	q.coordinates = {
			Eigen::Vector2d{ -s, -s }, Eigen::Vector2d{ 0, -s }, Eigen::Vector2d{ s, -s },
			Eigen::Vector2d{ -s, 0.0 }, Eigen::Vector2d{ 0.0, 0.0 }, Eigen::Vector2d{ s, 0.0 },
			Eigen::Vector2d{ -s, s } , Eigen::Vector2d{ 0.0, s } , Eigen::Vector2d{ s, s } };
	q.weights = { 25.0, 40.0, 25.0, 40.0, 64.0, 40.0, 25.0, 40.0, 25.0 };
	return q;
}

inline Quads gauss_order_3()
{
	Quads q;
	const double x1 = std::sqrt(3.0 / 7.0 - 2.0 / 7.0 * std::sqrt(6.0 / 5.0));
	const double x2 = std::sqrt(3.0 / 7.0 + 2.0 / 7.0 * std::sqrt(6.0 / 5.0));
	const double w1 = (18.0 + std::sqrt(30.0)) / 36.0;
	const double w2 = (18.0 - std::sqrt(30.0)) / 36.0;

	q.coordinates = {
		Eigen::Vector2d{ -x2, -x2 }, Eigen::Vector2d{ -x1, -x2 }, Eigen::Vector2d{ x1, -x2 }, Eigen::Vector2d{ x2, -x2 },
		Eigen::Vector2d{ -x2, -x1 }, Eigen::Vector2d{ -x1, -x1 }, Eigen::Vector2d{ x1, -x1 }, Eigen::Vector2d{ x2, -x1 },
		Eigen::Vector2d{ -x2,  x1 }, Eigen::Vector2d{ -x1,  x1 }, Eigen::Vector2d{ x1,  x1 }, Eigen::Vector2d{ x2,  x1 },
		Eigen::Vector2d{ -x2,  x2 }, Eigen::Vector2d{ -x1,  x2 }, Eigen::Vector2d{ x1,  x2 }, Eigen::Vector2d{ x2,  x2 } };

	q.weights = {
		w2 * w2, w1 * w2, w1 * w2, w2 * w2,
		w2 * w1, w1 * w1, w1 * w1, w2 * w1,
		w2 * w1, w1 * w1, w1 * w1, w2 * w1,
		w2 * w2, w1 * w2, w1 * w2, w2 * w2 };
	return q;
}

