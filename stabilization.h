#pragma once
#include "mesh.h"
#include "pde_solver.h"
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
	const SourceFunction& source);

MatrixSystem su_element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const double h,
	const SourceFunction& source);

MatrixSystem supg_element_matrix(
	Element e, const Mesh& m, int element_index,
	Eigen::MatrixXd advection,
	const double diffusion_coeff,
	const double h,
	const SourceFunction& source);
