#include "mesh.h"
#include <Eigen/Dense>
#include <stdexcept>
#include <vector>

Mesh CreateMesh(Element e,
    Eigen::Vector2d lower_bound, Eigen::Vector2d upper_bound)
{
    const int nx = e.x_elements;
    const int ny = e.y_elements;

    if (nx <= 0 || ny < 0 || upper_bound.x() <= lower_bound.x()) {
        throw std::invalid_argument("Invalid mesh dimensions or x bounds");
    }

    const double dx = (upper_bound.x() - lower_bound.x()) / nx;
    Mesh mesh;

    if (ny == 0) {
        // 1D: nx line elements and nx + 1 nodes
        if (e.nsd != 1 || e.nen != 2) {
            throw std::invalid_argument("1D elements require nsd=1 and nen=2");
        }

        mesh.coordinates.resize(nx + 1);
        mesh.connectivity.resize(nx, std::vector<int>(2));
        mesh.boundary.resize(nx + 1, 0);

        for (int i = 0; i <= nx; ++i) {
            mesh.coordinates[i] =
                Eigen::Vector2d(lower_bound.x() + i * dx, lower_bound.y());

            if (i < nx) {
                mesh.connectivity[i] = { i, i + 1 };
            }
        }
        mesh.boundary.front() = 1;
        mesh.boundary.back() = 2;
    }
    else {
        // 2D: nx * ny quadrilateral elements
        if (e.nsd != 2 || e.nen != 4 ||
            upper_bound.y() <= lower_bound.y()) {
            throw std::invalid_argument("Invalid 2D mesh parameters");
        }

        const double dy = (upper_bound.y() - lower_bound.y()) / ny;

        mesh.coordinates.resize((nx + 1) * (ny + 1));
        mesh.connectivity.resize(nx * ny, std::vector<int>(4));
        mesh.boundary.resize((nx + 1) * (ny + 1), 0);

        for (int j = 0; j <= ny; ++j) {
            for (int i = 0; i <= nx; ++i) {
                const int node = j * (nx + 1) + i;

                mesh.coordinates[node] = Eigen::Vector2d(
                    lower_bound.x() + i * dx,
                    lower_bound.y() + j * dy
                );

                if (j == 0)  mesh.boundary[node] = 1;           // bottom: B1
                else if (i == nx) mesh.boundary[node] = 2;      // right:  B2
                else if (j == ny) mesh.boundary[node] = 3;      // top:    B3
                else if (i == 0)  mesh.boundary[node] = 4;      // left:   B4

                if (i < nx && j < ny) {
                    const int elem = j * nx + i;
                    mesh.connectivity[elem] = {
                        node,
                        node + 1,
                        node + (nx + 1) + 1,
                        node + (nx + 1)
                    };
                }
            }
        }
    }
    return mesh;
}