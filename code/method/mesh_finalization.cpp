/*
Copyright (C) 2017  Liangliang Nan
https://3d.bk.tudelft.nl/liangliang/ - liangliang.nan@gmail.com

This program is free software; you can redistribute it and/or
modify it under the terms of the GNU General Public License
as published by the Free Software Foundation; either version 2
of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
*/

#include "mesh_finalization.h"

#include "../basic/logger.h"
#include "../model/map.h"
#include "../model/map_attributes.h"
#include "../model/map_builder.h"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

namespace {

typedef CGAL::Exact_predicates_inexact_constructions_kernel	Kernel;
typedef Kernel::Point_3										Point_3;

// Signed volume of a (closed, consistently oriented) polygon soup via the
// divergence theorem; positive when faces are oriented outward. Non-triangular
// faces are handled by a triangle fan, which is exact for the planar faces
// produced by the reconstruction.
double signed_volume(const std::vector<Point_3>& points,
					 const std::vector<std::vector<std::size_t> >& polygons)
{
	double volume = 0.0;
	for (std::size_t f = 0; f < polygons.size(); ++f) {
		const std::vector<std::size_t>& plg = polygons[f];
		if (plg.size() < 3)
			continue;
		const Point_3& p0 = points[plg[0]];
		for (std::size_t i = 1; i + 1 < plg.size(); ++i) {
			const Point_3& p1 = points[plg[i]];
			const Point_3& p2 = points[plg[i + 1]];
			volume += CGAL::to_double(CGAL::determinant(
				p0 - CGAL::ORIGIN, p1 - CGAL::ORIGIN, p2 - CGAL::ORIGIN));
		}
	}
	return volume / 6.0;
}

// Every edge of a closed mesh is used exactly once in each direction (i.e.
// twice in total) by a consistently oriented polygon soup.
bool soup_is_closed(const std::vector<std::vector<std::size_t> >& polygons)
{
	std::map<std::pair<std::size_t, std::size_t>, int> edge_use;
	for (std::size_t f = 0; f < polygons.size(); ++f) {
		const std::vector<std::size_t>& plg = polygons[f];
		for (std::size_t i = 0; i < plg.size(); ++i) {
			std::size_t s = plg[i];
			std::size_t t = plg[(i + 1) % plg.size()];
			if (s == t)
				continue;
			if (s > t)
				std::swap(s, t);
			edge_use[std::make_pair(s, t)] += 1;
		}
	}
	for (std::map<std::pair<std::size_t, std::size_t>, int>::const_iterator
			 it = edge_use.begin(); it != edge_use.end(); ++it) {
		if (it->second != 2)
			return false;
	}
	return true;
}

} // namespace

Map* build_finalized_mesh(const std::vector<Polygon3d>& faces,
						  const std::vector<Color>& colors,
						  bool& closed)
{
	closed = false;
	if (faces.empty())
		return nullptr;

	// index the faces as a polygon soup, merging vertices with identical
	// coordinates (the walls, the floor, and the roof faces are generated
	// independently and only coincide geometrically)
	std::vector<Point_3> points;
	std::vector<std::vector<std::size_t> > polygons;
	std::vector<Color> polygon_colors;

	typedef std::tuple<double, double, double> Key;
	std::map<Key, std::size_t> index_of;

	for (std::size_t f = 0; f < faces.size(); ++f) {
		const Polygon3d& face = faces[f];
		std::vector<std::size_t> plg;
		for (std::size_t i = 0; i < face.size(); ++i) {
			const vec3& p = face[i];
			const Key key(p.x, p.y, p.z);
			std::map<Key, std::size_t>::const_iterator pos = index_of.find(key);
			std::size_t idx;
			if (pos == index_of.end()) {
				idx = points.size();
				points.push_back(Point_3(p.x, p.y, p.z));
				index_of[key] = idx;
			}
			else
				idx = pos->second;
			// merging can produce consecutive duplicates within a face
			if (plg.empty() || plg.back() != idx)
				plg.push_back(idx);
		}
		while (plg.size() > 1 && plg.front() == plg.back())
			plg.pop_back();
		if (plg.size() < 3)
			continue;
		polygons.push_back(plg);
		polygon_colors.push_back(f < colors.size() ? colors[f] : Color());
	}

	if (polygons.empty())
		return nullptr;

	// make the face orientations globally consistent (this reorders vertices
	// within faces and may duplicate points around non-manifold vertices, but
	// it neither adds, removes, nor reorders faces)
	const bool orientable =
		CGAL::Polygon_mesh_processing::orient_polygon_soup(points, polygons);
	if (!orientable)
		Logger::warn("-") << "mesh is not orientable; some vertices were duplicated" << std::endl;

	closed = soup_is_closed(polygons);
	// Consistent orientation can still be globally inward; flip if so. The
	// signed volume is also meaningful for nearly-closed meshes (vertices
	// duplicated around non-manifold pinches), so the flip is not limited
	// to strictly closed ones.
	if (signed_volume(points, polygons) < 0) {
		for (std::size_t f = 0; f < polygons.size(); ++f)
			std::reverse(polygons[f].begin(), polygons[f].end());
	}

	// build a fresh map from the soup
	Map* mesh = new Map;
	{
		MapFacetAttribute<Color> color(mesh, "color");
		MapBuilder builder(mesh);
		builder.begin_surface();
		for (std::size_t i = 0; i < points.size(); ++i) {
			const Point_3& p = points[i];
			builder.add_vertex(vec3(CGAL::to_double(p.x()),
									CGAL::to_double(p.y()),
									CGAL::to_double(p.z())));
		}
		for (std::size_t f = 0; f < polygons.size(); ++f) {
			builder.begin_facet();
			const std::vector<std::size_t>& plg = polygons[f];
			for (std::size_t i = 0; i < plg.size(); ++i)
				builder.add_vertex_to_facet(int(plg[i]));
			builder.end_facet();
			if (builder.current_facet())
				color[builder.current_facet()] = polygon_colors[f];
		}
		builder.end_surface();
	}
	mesh->compute_facet_normals();
	return mesh;
}
