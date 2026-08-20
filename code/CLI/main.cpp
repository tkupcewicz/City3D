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

// City3D_CLI: command-line building reconstruction from airborne LiDAR.
//
// Two modes of operation:
//   * with --footprint <file>: reconstruct all buildings of a scene using
//     the provided footprint polygons (the CLI_Example_1 workflow);
//   * without --footprint: derive the footprint from the point cloud itself
//     (the CLI_Example_2 workflow), intended for a pre-segmented point
//     cloud of a single building.
//
// Unlike the two example programs, nothing is hard-coded: input/output
// files and the method parameters documented in Parameters.md are all
// taken from the command line.

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

#include "../model/point_set.h"
#include "../model/map.h"
#include "../model/map_io.h"
#include "../model/point_set_io.h"
#include "../method/method_global.h"
#include "../method/reconstruction.h"

namespace {

void print_usage(const char* program_name)
{
    std::cerr
        << "Usage: " << program_name << " <point_cloud.ply> <output_model.obj> [options]\n"
        << "\n"
        << "Reconstructs buildings from an airborne LiDAR point cloud.\n"
        << "\n"
        << "Options:\n"
        << "  --footprint <file>        Footprint polygons (OBJ or GeoJSON). If omitted, a\n"
        << "                            footprint is generated from the point cloud, which\n"
        << "                            assumes the cloud contains a single building.\n"
        << "  --save-footprint <file>   Save the footprint as used for the reconstruction\n"
        << "                            (after simplification / generation) to <file>.\n"
        << "  --min-points <N>          Minimal number of points of a planar segment (default: 40).\n"
        << "  --pixel-size <F>          Pixel size (meters) of the height map used for line\n"
        << "                            detection; recommended range [0.15, 0.3] (default: 0.15).\n"
        << "  --lambda-data-fitting <F>     Weight of the data fitting term (default: 0.34).\n"
        << "  --lambda-model-height <F>     Weight of the model height term (default: 0.04).\n"
        << "  --lambda-model-complexity <F> Weight of the model complexity term (default: 0.62).\n"
        << "  --solver-time-limit <S>   Wall-clock limit (seconds) for one face-selection\n"
        << "                            solve; the best solution found so far is used when\n"
        << "                            the limit is hit. 0 disables the limit (default: 600).\n"
        << "  --solver <scip|gurobi|highs>  Solver for the face selection step (default: "
#if defined(HAS_HIGHS)
        << "highs"
#elif defined(HAS_GUROBI)
        << "gurobi"
#else
        << "scip"
#endif
        << ").\n"
        << "  --help                    Show this message and exit.\n";
}

// A flag with a missing or malformed value is a usage error, never something
// to ignore silently: a typo in argv must not produce a result that merely
// looks like "the parameter has no effect".
bool value_for(int argc, char** argv, int i, const char* flag, double& out)
{
    if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << std::endl;
        return false;
    }
    char* end = nullptr;
    const double parsed = std::strtod(argv[i + 1], &end);
    if (end == argv[i + 1] || *end != '\0') {
        std::cerr << "invalid value for " << flag << ": " << argv[i + 1] << std::endl;
        return false;
    }
    out = parsed;
    return true;
}

bool string_for(int argc, char** argv, int i, const char* flag, std::string& out)
{
    if (i + 1 >= argc) {
        std::cerr << "missing value for " << flag << std::endl;
        return false;
    }
    out = argv[i + 1];
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return EXIT_SUCCESS;
        }
    }

    if (argc < 3) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    const std::string input_cloud_file = argv[1];
    const std::string output_file = argv[2];
    std::string footprint_file;
    std::string save_footprint_file;

#if defined(HAS_HIGHS)
    LinearProgramSolver::SolverName solver_name = LinearProgramSolver::HIGHS;
    const char* solver_string = "HiGHS";
#elif defined(HAS_GUROBI)
    LinearProgramSolver::SolverName solver_name = LinearProgramSolver::GUROBI;
    const char* solver_string = "Gurobi";
#else
    LinearProgramSolver::SolverName solver_name = LinearProgramSolver::SCIP;
    const char* solver_string = "SCIP";
#endif

    // Unlike the library default (unlimited for SCIP), the CLI limits each
    // face-selection solve to 10 minutes so a batch run cannot hang on a
    // single pathological building; --solver-time-limit 0 restores the old
    // behavior.
    Method::solver_time_limit = 600.0;

    for (int i = 3; i < argc; ++i) {
        const char* a = argv[i];
        double v = 0.0;
        if (std::strcmp(a, "--footprint") == 0) {
            if (!string_for(argc, argv, i, a, footprint_file)) return EXIT_FAILURE;
            ++i;
        } else if (std::strcmp(a, "--save-footprint") == 0) {
            if (!string_for(argc, argv, i, a, save_footprint_file)) return EXIT_FAILURE;
            ++i;
        } else if (std::strcmp(a, "--min-points") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            if (v <= 0) {
                std::cerr << "--min-points must be positive" << std::endl;
                return EXIT_FAILURE;
            }
            Method::min_points = v;
            ++i;
        } else if (std::strcmp(a, "--pixel-size") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            if (v <= 0) {
                std::cerr << "--pixel-size must be positive" << std::endl;
                return EXIT_FAILURE;
            }
            Method::pixel_size = v;
            ++i;
        } else if (std::strcmp(a, "--lambda-data-fitting") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            Method::lambda_data_fitting = v;
            ++i;
        } else if (std::strcmp(a, "--lambda-model-height") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            Method::lambda_model_height = v;
            ++i;
        } else if (std::strcmp(a, "--lambda-model-complexity") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            Method::lambda_model_complexity = v;
            ++i;
        } else if (std::strcmp(a, "--solver-time-limit") == 0) {
            if (!value_for(argc, argv, i, a, v)) return EXIT_FAILURE;
            if (v < 0) {
                std::cerr << "--solver-time-limit must be >= 0 (0 disables the limit)" << std::endl;
                return EXIT_FAILURE;
            }
            Method::solver_time_limit = v;
            ++i;
        } else if (std::strcmp(a, "--solver") == 0) {
            std::string s;
            if (!string_for(argc, argv, i, a, s)) return EXIT_FAILURE;
            if (s == "scip") {
                solver_name = LinearProgramSolver::SCIP;
                solver_string = "SCIP";
            } else if (s == "highs") {
#ifdef HAS_HIGHS
                solver_name = LinearProgramSolver::HIGHS;
                solver_string = "HiGHS";
#else
                std::cerr << "this build has no HiGHS support (configure with -DCITY3D_WITH_HIGHS=ON)" << std::endl;
                return EXIT_FAILURE;
#endif
            } else if (s == "gurobi") {
#ifdef HAS_GUROBI
                solver_name = LinearProgramSolver::GUROBI;
                solver_string = "Gurobi";
#else
                std::cerr << "this build has no Gurobi support (build with Gurobi installed to enable it)" << std::endl;
                return EXIT_FAILURE;
#endif
            } else {
                std::cerr << "unknown solver: " << s << " (expected 'scip', 'gurobi' or 'highs')" << std::endl;
                return EXIT_FAILURE;
            }
            ++i;
        } else {
            std::cerr << "unknown option: " << a << std::endl;
            print_usage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    std::cout << "parameters:"
              << " min_points=" << Method::min_points
              << " pixel_size=" << Method::pixel_size
              << " lambda_data_fitting=" << Method::lambda_data_fitting
              << " lambda_model_height=" << Method::lambda_model_height
              << " lambda_model_complexity=" << Method::lambda_model_complexity
              << " solver=" << solver_string
              << " solver_time_limit=" << Method::solver_time_limit
              << std::endl;

    std::cout << "loading point cloud: " << input_cloud_file << std::endl;
    PointSet* pset = PointSetIO::read(input_cloud_file);
    if (!pset) {
        std::cerr << "failed loading point cloud from file: " << input_cloud_file << std::endl;
        return EXIT_FAILURE;
    }

    Reconstruction recon;

    Map* footprint = nullptr;
    if (!footprint_file.empty()) {
        std::cout << "loading footprint: " << footprint_file << std::endl;
        // Footprint files store global XY coordinates with Z = 0. Translate
        // them into the local frame of the point cloud and place the ground
        // at the lowest point of the cloud (see also CLI_Example_1).
        const vec3& offset = pset->offset();
        footprint = MapIO::read(footprint_file, vec3(offset.x, offset.y, -pset->bbox().z_min()));
        if (!footprint) {
            std::cerr << "failed loading footprint from file: " << footprint_file << std::endl;
            delete pset;
            return EXIT_FAILURE;
        }
    } else {
        std::cout << "no footprint given; generating footprint from the point cloud..." << std::endl;
        footprint = recon.generate_footprint(pset);
        if (!footprint || footprint->size_of_facets() == 0) {
            std::cerr << "failed generating a footprint from the point cloud" << std::endl;
            delete pset;
            delete footprint;
            return EXIT_FAILURE;
        }
    }

    std::cout << "segmenting individual buildings..." << std::endl;
    recon.segmentation(pset, footprint);

    std::cout << "extracting roof planes..." << std::endl;
    if (!recon.extract_roofs(pset, footprint)) {
        std::cerr << "no roofs could be extracted" << std::endl;
        delete pset;
        delete footprint;
        return EXIT_FAILURE;
    }

    if (!save_footprint_file.empty()) {
        if (MapIO::save(save_footprint_file, footprint))
            std::cout << "footprint saved to: " << save_footprint_file << std::endl;
        else
            std::cerr << "failed to save footprint to: " << save_footprint_file << std::endl;
    }

    Map* result = new Map;
    std::cout << "reconstructing the buildings (using the " << solver_string << " solver)..." << std::endl;
    const bool status = recon.reconstruct(pset, footprint, result, solver_name);

    int rc = EXIT_FAILURE;
    if (status && result->size_of_facets() > 0) {
        if (MapIO::save(output_file, result)) {
            std::cout << "reconstruction result saved to: " << output_file << std::endl;
            rc = EXIT_SUCCESS;
        } else {
            std::cerr << "failed to save reconstruction result to: " << output_file << std::endl;
        }
    } else {
        std::cerr << "reconstruction failed" << std::endl;
    }

    delete pset;
    delete footprint;
    delete result;
    return rc;
}
