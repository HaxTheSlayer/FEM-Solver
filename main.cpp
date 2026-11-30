#include "quadrature.h"
#include "shape_func.h"
#include "mesh.h"

#include <iostream>
#include <Eigen/Dense>
#include <vector>
#include <cmath>


void check(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void check_near(double actual, double expected, const std::string& message)
{
    constexpr double tolerance = 1e-12;

    if (std::abs(actual - expected) > tolerance) {
        throw std::runtime_error(
            message + ": expected " + std::to_string(expected) +
            ", got " + std::to_string(actual)
        );
    }
}

void test_line_mesh()
{
    // Three elements on [0, 1].
    Element element{ 2, 1, 3, 0 };
    Mesh mesh = CreateMesh(
        element,
        Eigen::Vector2d(0.0, 0.0),
        Eigen::Vector2d(1.0, 0.0)
    );

    check(mesh.coordinates.size() == 4, "1D node count");
    check(mesh.connectivity.size() == 3, "1D element count");
    check(mesh.boundary.size() == 4, "1D boundary array size");

    check_near(mesh.coordinates[0].x(), 0.0, "1D first coordinate");
    check_near(mesh.coordinates[1].x(), 1.0 / 3.0, "1D second coordinate");
    check_near(mesh.coordinates[3].x(), 1.0, "1D last coordinate");

    check(mesh.connectivity[0] == std::vector<int>({ 0, 1 }),
        "1D first connectivity");
    check(mesh.connectivity[2] == std::vector<int>({ 2, 3 }),
        "1D last connectivity");

    check(mesh.boundary[0] == 1, "1D left boundary");
    check(mesh.boundary[1] == 0, "1D interior node");
    check(mesh.boundary[3] == 2, "1D right boundary");
}

void test_quad_mesh()
{
    // 3 x 3 elements on the unit square.
    Element element{ 4, 2, 3, 3 };
    Mesh mesh = CreateMesh(
        element,
        Eigen::Vector2d(0.0, 0.0),
        Eigen::Vector2d(1.0, 1.0)
    );

    check(mesh.coordinates.size() == 16, "2D node count");
    check(mesh.connectivity.size() == 9, "2D element count");
    check(mesh.boundary.size() == 16, "2D boundary array size");

    check(mesh.coordinates[0].isApprox(Eigen::Vector2d(0.0, 0.0)),
        "2D first coordinate");
    check(mesh.coordinates[5].isApprox(
        Eigen::Vector2d(1.0 / 3.0, 1.0 / 3.0)),
        "2D interior coordinate");
    check(mesh.coordinates[15].isApprox(Eigen::Vector2d(1.0, 1.0)),
        "2D last coordinate");

    check(mesh.connectivity[4] == std::vector<int>({ 5, 6, 10, 9 }),
        "2D element 5 connectivity");

    check(mesh.boundary[5] == 0, "2D interior boundary code");
}

void test_quadrature()
{
    const Quads line = gauss_order_0(1);
    check(line.coordinates.size() == 1, "1D quadrature point count");
    check(line.weights.size() == 1, "1D quadrature weight count");
    check_near(line.coordinates[0].x(), 0.0, "1D quadrature point");
    check_near(line.weights[0], 2.0, "1D quadrature weight");

    const Quads quad = gauss_order_1(2);
    check(quad.coordinates.size() == 4, "2D quadrature point count");
    check(quad.weights.size() == 4, "2D quadrature weight count");

    const double s = 1.0 / std::sqrt(3.0);
    check(quad.coordinates[0].isApprox(Eigen::Vector2d(-s, -s)),
        "First 2D quadrature point");

    double weight_sum = 0.0;
    for (double weight : quad.weights) {
        weight_sum += weight;
    }
    check_near(weight_sum, 4.0, "2D quadrature weight sum");
}

void test_shape_functions()
{
    const double s = 1.0 / std::sqrt(3.0);
    const Eigen::Vector2d point(-s, -s);

    const auto N = shape_func(2, point);
    const auto dN = shape_func_grad(2, point);

    check(N.size() == 4, "Quad shape function count");
    check(dN.rows() == 2 && dN.cols() == 4,
        "Quad gradient dimensions");

    check_near(N[0] + N[1] + N[2] + N[3], 1.0,
        "Partition of unity");

    for (int row = 0; row < 2; ++row) {
        check_near(dN.row(row).sum(), 0.0,
            "Sum of reference derivatives");
    }

    check_near(N[0], 0.25 * (1.0 + s) * (1.0 + s),
        "First shape function at first quadrature point");
    check_near(dN(0, 0), -0.25 * (1.0 + s),
        "First xi derivative");
    check_near(dN(1, 3), 0.25 * (1.0 + s),
        "Fourth eta derivative");
}

struct Integrals {
    double N1 = 0.0;
    double dN1_dx = 0.0;
};

Integrals integrate_first_shape_function(
    int nsd,
    std::vector<Eigen::Vector2d> nodes,
    const Quads& quadrature)
{
    Integrals result;

    for (std::size_t q = 0; q < quadrature.coordinates.size(); ++q) {
        // Local variable also works if your functions currently take
        // quad_point by non-const reference.
        Eigen::Vector2d point = quadrature.coordinates[q];

        const auto N = shape_func(nsd, point);
        const Eigen::MatrixXd J = Jacobian(nsd, nodes, point);
        const Eigen::MatrixXd dN_xy =
            shape_func_grad_xy(nsd, nodes, point);

        const double detJ = J.determinant();
        check(detJ > 0.0, "Jacobian determinant must be positive");

        const double integration_factor =
            quadrature.weights[q] * std::abs(detJ);

        result.N1 += integration_factor * N[0];
        result.dN1_dx += integration_factor * dN_xy(0, 0);
    }

    return result;
}

void test_line_element()
{
    std::vector<Eigen::Vector2d> nodes = {
        Eigen::Vector2d(0.0, 0.0),
        Eigen::Vector2d(1.0, 0.0)
    };

    const Eigen::Vector2d midpoint(0.0, 0.0);
    const Eigen::MatrixXd J = Jacobian(1, nodes, midpoint);

    check(J.rows() == 1 && J.cols() == 1, "1D Jacobian dimensions");
    check_near(J(0, 0), 0.5, "1D Jacobian");

    const Integrals integrals =
        integrate_first_shape_function(1, nodes, gauss_order_0(1));

    check_near(integrals.N1, 0.5, "Integral of 1D N1");
    check_near(integrals.dN1_dx, -1.0,
        "Integral of 1D dN1/dx");
}

void test_quad_element()
{
    // Physical node order: bottom-left, bottom-right,
    // top-right, top-left.
    std::vector<Eigen::Vector2d> nodes = {
        Eigen::Vector2d(0.0, 0.0),
        Eigen::Vector2d(1.0, 0.0),
        Eigen::Vector2d(1.0, 1.0),
        Eigen::Vector2d(0.0, 1.0)
    };

    const Eigen::Vector2d center(0.0, 0.0);
    const Eigen::MatrixXd J = Jacobian(2, nodes, center);

    check(J.rows() == 2 && J.cols() == 2, "2D Jacobian dimensions");

    Eigen::Matrix2d expected_J = Eigen::Matrix2d::Zero();
    expected_J(0, 0) = 0.5;
    expected_J(1, 1) = 0.5;

    check(J.isApprox(expected_J), "Unit-square Jacobian");
    check_near(J.determinant(), 0.25,
        "Unit-square Jacobian determinant");

    const Integrals integrals =
        integrate_first_shape_function(2, nodes, gauss_order_1(2));

    check_near(integrals.N1, 0.25, "Integral of 2D N1");
    check_near(integrals.dN1_dx, -0.5,
        "Integral of 2D dN1/dx");
}

int main()
{
    try {
        test_line_mesh();
        test_quad_mesh();
        test_quadrature();
        test_shape_functions();
        test_line_element();
        test_quad_element();

        std::cout << "All Exercise 1 and 2 tests passed.\n";
        return 0;
    }
    catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}

