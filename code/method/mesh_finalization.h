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

#ifndef _MESH_FINALIZATION_H_
#define _MESH_FINALIZATION_H_

#include "../math/math_types.h"
#include "../basic/color.h"

#include <vector>

class Map;

// Builds a clean mesh for a single building from a soup of face polygons
// (the selected roof faces, the extruded walls, and the floor):
//  - vertices with identical coordinates are merged, so faces that merely
//    touch geometrically become topologically connected;
//  - face orientations are made globally consistent and, when the mesh is
//    closed, all faces are oriented outward (see issue #21).
//
// 'colors' must have one entry per face; it is transferred to the "color"
// facet attribute of the result. 'closed' reports whether the resulting
// mesh is closed (watertight); the mesh is returned best-effort even when
// it is not.
Map* build_finalized_mesh(const std::vector<Polygon3d>& faces,
                          const std::vector<Color>& colors,
                          bool& closed);

#endif
