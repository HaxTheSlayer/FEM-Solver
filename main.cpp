#include "quadrature.h"
#include "shape_func.h"
#include "mesh.h"
#include "pde_solver.h"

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

void poisson_test()
{
    Element e;
    e.nsd = 1;
    e.nen = 2;
    e.x_elements = 2;
    e.y_elements = 0;

    const Eigen::Vector2d lb = { 0, 0 };
    const Eigen::Vector2d ub = { 1, 0 };
    const std::vector<double> source_vals(3, 1.0);

    const Mesh mesh = CreateMesh(e, lb, ub);
    Eigen::MatrixXd advection(1, 1);
    advection << 2.0;
    const double diffusion_coeff = 1;


    MatrixSystem element_one = element_matrix(e, mesh, 0, advection, diffusion_coeff, source_vals);
    MatrixSystem global = global_matrix(e, mesh, advection, diffusion_coeff, source_vals);
    apply_dirichlet(global, { {0, 1.0}, {2, 0.0} });

    std::cout << "1st Elements k and f \n" << element_one.K << "\n" << element_one.f;
    std::cout << "Global k and f \n" << global.K << "\n" << global.f;
}


int main()
{
    poisson_test();
}

