#include "quadrature.h"
#include "shape_func.h"
#include "mesh.h"
#include "pde_solver.h"
#include "stabilization.h"

#include <iostream>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <filesystem>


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

void write_solutions_csv(
    const std::string& filename,
    const Mesh& mesh,
    int nsd,
    const std::vector<std::pair<std::string, Eigen::VectorXd>>& solutions)
{
    if (nsd != 1 && nsd != 2) {
        throw std::invalid_argument("nsd must be 1 or 2");
    }

    const auto nn = static_cast<Eigen::Index>(mesh.coordinates.size());
    for (const auto& [name, values] : solutions) {
        if (values.size() != nn) {
            throw std::invalid_argument(
                "Solution '" + name + "' has the wrong number of nodes");
        }
    }

    std::ofstream file(filename);
    if (!file) {
        throw std::runtime_error("Could not open " + filename);
    }

    file << "node,x";
    if (nsd == 2) file << ",y";
    for (const auto& [name, values] : solutions) {
        file << ',' << name;
    }
    file << '\n';

    file << std::setprecision(17);

    for (Eigen::Index i = 0; i < nn; ++i) {
        file << i << ',' << mesh.coordinates[i].x();
        if (nsd == 2) file << ',' << mesh.coordinates[i].y();

        for (const auto& [name, values] : solutions) {
            file << ',' << values(i);
        }
        file << '\n';
    }

    if (!file) {
        throw std::runtime_error("Failed while writing " + filename);
    }
}

void poisson_test()
{
    Element e;
    e.nsd = 2;
    e.nen = 4;
    e.x_elements = 10;
    e.y_elements = 10;

    const Eigen::Vector2d lb = { 0, 0 };
    const Eigen::Vector2d ub = { 1.0, 1.0 };

    const Mesh mesh = CreateMesh(e, lb, ub);
    Eigen::MatrixXd advection(1, 2);
    advection << sqrt(3) / 2.0, 0.5;

    const double h = (ub.x() - lb.x()) / e.x_elements;
    const double Pe = 500.0;
    const double diffusion_coeff = (advection.norm() * h) / (2 * Pe);
    const std::unordered_map<int, double> dirichlet_values = make_2d_dirichlet_map(mesh);

    SourceFunction uniform_source = [](const Eigen::Vector2d&) {
        return 1.0;
        };

    SourceFunction zero_source = [](const Eigen::Vector2d&) {
        return 0.0;
        };

    SourceFunction gaussian_source = [](const Eigen::Vector2d& point) {
        const double x = point.x();
        return 5.0 * std::exp(-100.0 * std::pow(x - 1.0 / 8.0, 2))
            - 5.0 * std::exp(-100.0 * std::pow(x - 1.0 / 4.0, 2));
        };

    MatrixSystem global_gelerikan = assemble_global(mesh, [&](int elem) {
        return element_matrix(
            e, mesh, elem, advection, diffusion_coeff, zero_source);
        });
    apply_dirichlet(global_gelerikan, dirichlet_values);
    const Eigen::VectorXd solution_gelerikan =
        global_gelerikan.K.partialPivLu().solve(global_gelerikan.f);

    MatrixSystem global_ad = assemble_global(mesh, [&](int elem) {
        return ad_element_matrix(
            e, mesh, elem, advection, diffusion_coeff, h, zero_source);
        });
    apply_dirichlet(global_ad, dirichlet_values);
    const Eigen::VectorXd solution_ad =
        global_ad.K.partialPivLu().solve(global_ad.f);


    /*MatrixSystem global_su = assemble_global(mesh, [&](int elem) {
        return su_element_matrix(
            e, mesh, elem, advection, diffusion_coeff, h, gaussian_source);
        });
    apply_dirichlet(global_su, { {0, 0}, {10, 0} });
    const Eigen::VectorXd solution_su =
        global_su.K.partialPivLu().solve(global_su.f);*/

    MatrixSystem global_supg = assemble_global(mesh, [&](int elem) {
        return supg_element_matrix(
            e, mesh, elem, advection, diffusion_coeff, h, zero_source);
        });
    apply_dirichlet(global_supg, dirichlet_values);
    const Eigen::VectorXd solution_supg =
        global_supg.K.partialPivLu().solve(global_supg.f);

    namespace fs = std::filesystem;

    const fs::path output_dir = "../results";
    fs::create_directories(output_dir);

    write_solutions_csv(
        (output_dir / "uniform_2d_pe500.csv").string(),
        mesh,
        2,
        {
            {"Galerkin", solution_gelerikan},
            {"AD", solution_ad},
            {"SUPG", solution_supg}
        }
    );

    std::cout << "Solution Gelerikan \n" << solution_gelerikan << std::endl;
    std::cout << "Solution AD \n" << solution_ad << std::endl;
    std::cout << "Solution SUPG \n" << solution_supg << std::endl;
}


int main()
{
    poisson_test();
}