#pragma once
#include <Eigen/Dense>
#include <vector>

struct Element
{
	int nen;
	int nsd;
	int x_elements;
	int y_elements;
};

struct Mesh
{
	std::vector<Eigen::Vector2d> coordinates;
	std::vector<std::vector<int>> connectivity;
	std::vector<int> boundary;
};

Mesh CreateMesh(Element e, 
	Eigen::Vector2d lower_bound, Eigen::Vector2d upper_bound);
