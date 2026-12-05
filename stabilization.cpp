#include "pde_solver.h"
#include "mesh.h"
#include "quadrature.h"
#include "shape_func.h"

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <functional>

using SourceFunction = std::function<double(const Eigen::Vector2d&)>;

MatrixSystem ad_element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const double h,
	const SourceFunction& source)
{
	MatrixSystem Element_Matrix;
	Eigen::MatrixXd Kab_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::MatrixXd Ca_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::VectorXd fa_e = Eigen::VectorXd::Zero(e.nen);
	const double new_diffusion = diffusion_coeff + (advection.norm() * h) / 2.0;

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
		Kab_e += factor * (dN_xy.transpose() * dN_xy) * new_diffusion;
		Ca_e += factor * N.transpose() * (advection * dN_xy);
		fa_e += factor * N.transpose() * sq;
	}
	Element_Matrix.K = Kab_e + Ca_e;
	Element_Matrix.f = fa_e;

	return Element_Matrix;
}

MatrixSystem su_element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const double h,
	const SourceFunction& source)
{
	MatrixSystem Element_Matrix;
	Eigen::MatrixXd Kab_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::MatrixXd Ca_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::MatrixXd S_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::VectorXd fa_e = Eigen::VectorXd::Zero(e.nen);
	
	const double Pe = (advection.norm() * h) / (2 * diffusion_coeff);
	double beta;
	if (Pe != 0)
		 beta = (1 / std::tanh(Pe)) - (1 / Pe);
	else
		 beta = 0;

	const double new_diffusion = beta * advection.norm() * (h / 2);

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
		Eigen::MatrixXd g = advection * dN_xy;

		Eigen::Vector2d physical_point = Eigen::Vector2d::Zero();

		for (int i = 0; i < e.nen; ++i) {
			physical_point += N(0, i) * node_points[i];
		}

		const double sq = source(physical_point);

		const double factor = q.weights[k] * std::abs(J.determinant());
		Kab_e += factor * (dN_xy.transpose() * dN_xy) * diffusion_coeff;
		Ca_e += factor * N.transpose() * (advection * dN_xy);
		if(advection.norm() != 0)
			S_e += factor * (new_diffusion / advection.squaredNorm()) * (g.transpose() * g);

		fa_e += factor * N.transpose() * sq;
	}
	Element_Matrix.K = Kab_e + Ca_e + S_e;
	Element_Matrix.f = fa_e;

	return Element_Matrix;
}

MatrixSystem supg_element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const double h,
	const SourceFunction& source)
{
	MatrixSystem Element_Matrix;
	Eigen::MatrixXd Kab_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::MatrixXd Ca_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::MatrixXd Sab_e = Eigen::MatrixXd::Zero(e.nen, e.nen);
	Eigen::VectorXd fa_e = Eigen::VectorXd::Zero(e.nen);
	Eigen::VectorXd Sa_e = Eigen::VectorXd::Zero(e.nen);

	const double Pe = (advection.norm() * h) / (2 * diffusion_coeff);
	double tau;
	if (advection.norm() != 0)
		 tau = (h / (2 * advection.norm())) / (sqrt(1 + 9 / (Pe * Pe)));
	else
		 tau = 0;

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
		Eigen::MatrixXd g = advection * dN_xy;

		Eigen::Vector2d physical_point = Eigen::Vector2d::Zero();

		for (int i = 0; i < e.nen; ++i) {
			physical_point += N(0, i) * node_points[i];
		}

		const double sq = source(physical_point);

		const double factor = q.weights[k] * std::abs(J.determinant());
		Kab_e += factor * (dN_xy.transpose() * dN_xy) * diffusion_coeff;
		Ca_e += factor * N.transpose() * (advection * dN_xy);
		Sab_e += factor * tau * (g.transpose() * g);

		fa_e += factor * N.transpose() * sq;
		Sa_e += factor * tau * (g.transpose() * sq);
	}
	Element_Matrix.K = Kab_e + Ca_e + Sab_e;
	Element_Matrix.f = fa_e + Sa_e;

	return Element_Matrix;
}

