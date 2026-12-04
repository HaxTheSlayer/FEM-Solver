#pragma once
#include "mesh.h"
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <unordered_map>

struct MatrixSystem
{
	Eigen::MatrixXd K;
	Eigen::MatrixXd f;
};

MatrixSystem element_matrix(
	Element e, const Mesh& m, int node_num, 
	Eigen::MatrixXd advection, 
	const double diffusion_coeff,
	const std::vector<double>& source_vals);

MatrixSystem global_matrix(
	Element e, const Mesh& mesh,
	const Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const std::vector<double>& source_vals);

void apply_dirichlet(
	MatrixSystem& global,
	const std::unordered_map<int, double>& dirichlet_values);