#pragma once
#include <Eigen/Dense>
#include <vector>
#include <cmath>

inline Eigen::MatrixXd shape_func(int nsd, Eigen::Vector2d reference_cd)
{
	double xi = reference_cd.x();
	double eta = reference_cd.y();

	if (nsd == 1)
	{
        Eigen::MatrixXd val(1, 2);
		val << 0.5 * (1 - xi), 0.5 * (1 + xi);
		return val;
	}
	else
	{
        Eigen::MatrixXd val(1, 4);
		val <<
			0.25 * (1 - xi) * (1 - eta),
			0.25 * (1 + xi) * (1 - eta),
			0.25 * (1 + xi) * (1 + eta),
			0.25 * (1 - xi) * (1 + eta);
		return val;
	}
}

inline Eigen::MatrixXd shape_func_grad(
    int nsd, Eigen::Vector2d reference_cd)
{
    const double xi = reference_cd.x();
    const double eta = reference_cd.y();

    if (nsd == 1) {
        Eigen::MatrixXd val(1, 2);
        val << -0.5, 0.5;
        return val;
    }

    if (nsd == 2) {
        Eigen::MatrixXd val(2, 4);
        val <<
            -0.25 * (1 - eta), 0.25 * (1 - eta),
            0.25 * (1 + eta), -0.25 * (1 + eta),

            -0.25 * (1 - xi), -0.25 * (1 + xi),
            0.25 * (1 + xi), 0.25 * (1 - xi);
        return val;
    }
}

Eigen::MatrixXd Jacobian(
	int nsd, const std::vector<Eigen::Vector2d>& node_points, 
	const Eigen::Vector2d& quad_point);

inline Eigen::MatrixXd shape_func_grad_xy(
    int nsd,
    const std::vector<Eigen::Vector2d>& node_points,
    const Eigen::Vector2d& quad_point)
{
    const Eigen::MatrixXd J = Jacobian(nsd, node_points, quad_point);
    const Eigen::MatrixXd dN = shape_func_grad(nsd, quad_point);

    return J.inverse() * dN;
}


