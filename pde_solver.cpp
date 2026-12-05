#include "pde_solver.h"
#include "mesh.h"
#include "quadrature.h"
#include "shape_func.h"

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <functional>

using SourceFunction = std::function<double(const Eigen::Vector2d&)>;

MatrixSystem element_matrix(
    Element e, const Mesh& m, int element_index, 
    Eigen::MatrixXd advection,
    const double diffusion_coeff,
    const SourceFunction& source)
{
	MatrixSystem Element_Matrix;
	Eigen::MatrixXd Kab_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
    Eigen::MatrixXd Ca_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::VectorXd fa_e = Eigen::VectorXd::Zero(e.nen);

	std::vector<Eigen::Vector2d> node_points(e.nen);
	for (int j = 0; j < e.nen; j++)
	{
		node_points[j] = m.coordinates[m.connectivity[element_index][j]];
	}

	Quads q = gauss_order_1(e.nsd);

	for (size_t k = 0; k < q.coordinates.size(); k++)
	{
		Eigen::MatrixXd N = shape_func(e.nsd, q.coordinates[k]);
		Eigen::MatrixXd J = Jacobian(e.nsd, node_points, q.coordinates[k]);
		Eigen::MatrixXd dN_xy = shape_func_grad_xy(e.nsd, node_points, q.coordinates[k]);

        Eigen::Vector2d physical_point = Eigen::Vector2d::Zero();

        for (int i = 0; i < e.nen; ++i) {
            physical_point += N(0, i) * node_points[i];
        }

        const double sq = source(physical_point);

		const double factor = q.weights[k] * std::abs(J.determinant());
		Kab_e +=  factor * (dN_xy.transpose() * dN_xy) * diffusion_coeff;
        Ca_e += factor * N.transpose() * (advection * dN_xy);  
		fa_e += factor * N.transpose() * sq;
  	}
	Element_Matrix.K = Kab_e + Ca_e;
	Element_Matrix.f = fa_e;

	return Element_Matrix;
}

MatrixSystem assemble_global(
    const Mesh& mesh,
    const std::function<MatrixSystem(int)>& make_local)
{
    const int nn = static_cast<int>(mesh.coordinates.size());

    MatrixSystem global;
    global.K = Eigen::MatrixXd::Zero(nn, nn);
    global.f = Eigen::VectorXd::Zero(nn);

    for (int elem = 0; elem < static_cast<int>(mesh.connectivity.size()); ++elem) {
        const MatrixSystem local = make_local(elem);
        const auto& nodes = mesh.connectivity[elem];

        for (int a = 0; a < static_cast<int>(nodes.size()); ++a) {
            const int A = nodes[a];
            global.f(A) += local.f(a);

            for (int b = 0; b < static_cast<int>(nodes.size()); ++b) {
                const int B = nodes[b];
                global.K(A, B) += local.K(a, b);
            }
        }
    }

    return global;
}

std::unordered_map<int, double> make_2d_dirichlet_map(const Mesh& mesh)
{
    if (mesh.boundary.size() != mesh.coordinates.size()) {
        throw std::invalid_argument("Boundary array has the wrong size");
    }

    std::unordered_map<int, double> values;

    for (int node = 0; node < static_cast<int>(mesh.coordinates.size()); ++node) {
        const int code = mesh.boundary[node];
        const auto& point = mesh.coordinates[node];

        if (code == 1) {             
            values[node] = 0.0;
        }
        else if (code == 4) {        
            values[node] = (point.y() > 0.2) ? 1.0 : 0.0;
        }
    }

    return values;
}

void apply_dirichlet(
    MatrixSystem& global,
    const std::unordered_map<int, double>& dirichlet_values)
{
    const int nn = static_cast<int>(global.f.size());

    for (int A = 0; A < nn; ++A) {
        if (dirichlet_values.find(A) != dirichlet_values.end()) {
            continue; 
        }

        for (const auto& [D, value] : dirichlet_values) {
            global.f(A) -= global.K(A, D) * value;
        }
    }
    for (const auto& [D, value] : dirichlet_values) {
        global.K.row(D).setZero();
        global.K.col(D).setZero();
        global.K(D, D) = 1.0;
        global.f(D) = value;
    }
}