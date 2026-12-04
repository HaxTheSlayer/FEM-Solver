#include "pde_solver.h"
#include "mesh.h"
#include "quadrature.h"
#include "shape_func.h"

#include <Eigen/Dense>
#include <vector>
#include <cmath>

MatrixSystem element_matrix(
    Element e, const Mesh& m, int element_index, 
    Eigen::MatrixXd advection,
    const double diffusion_coeff,
    const std::vector<double>& source_vals)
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

		const double factor = q.weights[k] * std::abs(J.determinant());
		Kab_e +=  factor * (dN_xy.transpose() * dN_xy) * diffusion_coeff;
        Ca_e += factor * N.transpose() * (advection * dN_xy);  
		fa_e += factor * N.transpose() * source_vals[element_index];
  	}
	Element_Matrix.K = Kab_e + Ca_e;
	Element_Matrix.f = fa_e;

	return Element_Matrix;
}

MatrixSystem global_matrix(
    Element e, const Mesh& mesh,
    const Eigen::MatrixXd advection,
    const double diffusion_coeff,
    const std::vector<double>& source_vals)
{
    const int nn = static_cast<int>(mesh.coordinates.size());
    const int ne = static_cast<int>(mesh.connectivity.size());

    MatrixSystem global;
    global.K = Eigen::MatrixXd::Zero(nn, nn);
    global.f = Eigen::VectorXd::Zero(nn);

    for (int elem = 0; elem < ne; ++elem) 
	{
        MatrixSystem local =
            element_matrix(e, mesh, elem, advection, diffusion_coeff, source_vals);

        const auto& connections = mesh.connectivity[elem];

        for (int a = 0; a < e.nen; ++a) 
		{
            const int A = connections[a];
            global.f(A) += local.f(a);

            for (int b = 0; b < e.nen; ++b) 
			{
                const int B = connections[b];
                global.K(A, B) += local.K(a, b);
            }
        }
    }

    return global;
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