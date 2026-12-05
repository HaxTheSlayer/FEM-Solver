#pragma once
#include "mesh.h"
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <unordered_map>
#include <functional>

using SourceFunction = std::function<double(const Eigen::Vector2d&)>;

struct MatrixSystem
{
	Eigen::MatrixXd K;
	Eigen::MatrixXd f;
};

inline double gaussian_source(double x)
{
	return 5.0 * std::exp(-100.0 * std::pow(x - 1.0 / 8.0, 2))
		- 5.0 * std::exp(-100.0 * std::pow(x - 1.0 / 4.0, 2));
};

MatrixSystem element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection, 
	const double diffusion_coeff,
	const SourceFunction& source);

MatrixSystem assemble_global(
	const Mesh& mesh,
	const std::function<MatrixSystem(int)>& make_local);

std::unordered_map<int, double> make_2d_dirichlet_map(const Mesh& mesh);

void apply_dirichlet(
	MatrixSystem& global,
	const std::unordered_map<int, double>& dirichlet_values);