#include "shape_func.h"
#include <Eigen/Dense>
#include <vector>
#include <cmath>

Eigen::MatrixXd Jacobian(
    int nsd,
    const std::vector<Eigen::Vector2d>& node_points,
    const Eigen::Vector2d& quad_point)
{
    const auto dN = shape_func_grad(nsd, quad_point);

    if (nsd == 1) {
        if (node_points.size() != 2)
            throw std::invalid_argument("A line element needs 2 nodes");

        Eigen::MatrixXd j(1, 1);
        j(0, 0) = dN(0, 0) * node_points[0].x()
            + dN(0, 1) * node_points[1].x();
        return j;
    }

    if (nsd == 2) {
        if (node_points.size() != 4)
            throw std::invalid_argument("A quad element needs 4 nodes");

        Eigen::MatrixXd j = Eigen::MatrixXd::Zero(2, 2);

        for (int i = 0; i < 4; ++i) {
            j(0, 0) += dN(0, i) * node_points[i].x();
            j(0, 1) += dN(0, i) * node_points[i].y();
            j(1, 0) += dN(1, i) * node_points[i].x();
            j(1, 1) += dN(1, i) * node_points[i].y();
        }
        return j;
    }

    throw std::invalid_argument("nsd must be 1 or 2");
}
