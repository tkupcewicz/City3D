#include "reconstruction.h"
#include "hypothesis_generator.h"
#include "mesh_finalization.h"
#include "face_selection.h"
#include "point_set_normals.h"
#include "cgal_types.h"
#include "point_set_region_growing.h"
#include "../basic/logger.h"
#include "../basic/progress.h"
#include "../basic/stop_watch.h"
#include "../basic/file_utils.h"
#include "../model/kdtree_search.h"
#include "../model/map_geometry.h"
#include "../model/map_io.h"
#include "method_global.h"
#include "../model/map_circulators.h"
#include "../model/map_builder.h"
#include "../method/dbscan.h"
#include "../renderer/tessellator.h"
#include "../renderer/mesh_render.h"
#include "alpha_shape_boundary.h"
#include "otr2_edge_simplify.h"
#include "../model/point_set_io.h"
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/intersections.h>
#include <CGAL/bounding_box.h>
#include <CGAL/Projection_traits_xy_3.h>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <utility>
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/interpolation_functions.h>
#include <CGAL/Constrained_Delaunay_triangulation_2.h>
#include <CGAL/Constrained_triangulation_plus_2.h>
#include <CGAL/mark_domain_in_triangulation.h>
#include <boost/property_map/property_map.hpp>
#include <unordered_map>
#include <map>
#include <set>
#include <tuple>

typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef K::FT FT;
typedef K::Point_3 Point_3d;
typedef CGAL::Projection_traits_xy_3<K> Gt;
typedef CGAL::Delaunay_triangulation_2<Gt> Delaunay_triangulation;
typedef Delaunay_triangulation::Face_handle Face_handle;

double image_x_min;
double image_y_min;
double image_delta_res;


Reconstruction::Reconstruction()
 : width_(400), height_(400)
{
}


void Reconstruction::segmentation(PointSet* pset, Map *footprint, bool simplify_footprint)
{
    if (!pset) {
        Logger::warn("-") << "point cloud data does not exist" << std::endl;
        return;
    }

    // setup intermediate directory
    Method::intermediate_dir = FileUtils::name_less_extension(pset->name()) + "_TEMP";
    if (FileUtils::is_directory(Method::intermediate_dir)) {
        if (!FileUtils::delete_directory(Method::intermediate_dir))
            Logger::err("-") << "failed to delete existing intermediate directory: " << Method::intermediate_dir << std::endl;
    }
    if (!FileUtils::create_directory(Method::intermediate_dir))
        Logger::err("-") << "failed to create intermediate directory: " << Method::intermediate_dir << std::endl;

    if (footprint) {
        if (simplify_footprint)
            footprint_simplification(footprint);
    }
    else
        Logger::warn("-") << "foot print data does not exist" << std::endl;

    pset->groups().clear();

    StopWatch w;

    KdTreeSearch_var kdtree = new KdTreeSearch;
    kdtree->begin();
    // I need a 2D version of the point cloud
    std::vector<vec3> backup_points = pset->points();
    std::vector<vec3> points = pset->points();

    const double z_footprint = footprint->bbox().z_min();
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        points[i].z = z_footprint;
        kdtree->add_point(&points[i]);
    }
    kdtree->end();
    w.start();

    MapFacetAttribute<VertexGroup::Ptr> buildings(footprint, "buildings");

    std::vector<VertexGroup::Ptr> &groups = pset->groups();
    ProgressLogger progress(footprint->size_of_facets());
    FOR_EACH_FACET_CONST(Map, footprint, it)
    {
        const Polygon3d &plg = it->to_polygon();
        Polygon2d plg2d;
        Box3d box;
        for (std::size_t i = 0; i < plg.size(); ++i)
        {
            const vec3 &p = plg[i];
            plg2d.push_back(vec2(p.x, p.y));
            box.add_point(vec3(p.x, p.y, z_footprint));
        }

        std::vector<unsigned int> nbs;
        double r = box.radius();
        kdtree->find_points_in_radius(box.center(), r * r, nbs);

        std::vector<unsigned char> inside(nbs.size(), 0);
#pragma omp parallel for
        for (int i = 0; i < nbs.size(); ++i)
        {
            unsigned int idx = nbs[i];
            vec2 p(points[idx].x, points[idx].y);
            if (Geom::point_is_in_polygon(plg2d, p))
            {
                inside[i] = 1;
            }
        }

        VertexGroup::Ptr g = new VertexGroup;
        for (int i = 0; i < nbs.size(); ++i)
        {
            if (inside[i])
            {
                g->push_back(nbs[i]);
            }
        }
        if (!g->empty())
        {
            g->set_color(random_color());
            groups.push_back(g);
            buildings[it] = g;
        }

        progress.next();
    }

}

int Reconstruction::extract_building_roof(PointSet *pset,
                                           VertexGroup *building,
                                           unsigned int min_support)
{
    std::vector<unsigned int> p_index = *building;
    std::vector<unsigned int> remaining_ind;

    RegionGrowingDectetor rg;
    //std::cout<<"min_support: "<<min_support<<std::endl;
    const std::vector<VertexGroup::Ptr> &roofs = rg.detect(pset, p_index, min_support);
    if (roofs.empty())
        return 0;

    for (std::size_t j = 0; j < roofs.size(); ++j)
    {
        const Color &c = random_color();
        roofs[j]->set_color(c);
    }
    building->set_children(roofs);
    //Logger::out("-") << roofs.size() << " roof planes extracted" << std::endl;
    return roofs.size();
}

bool Reconstruction::extract_roofs(PointSet *pset, Map *footprint)
{
    if (!pset) {
        Logger::warn("-") << "point cloud data does not exist" << std::endl;
        return false;
    }

    if (!footprint)
    {
        Logger::warn("-") << "footprint does not exist. You must either load it or generate it by clicking the 'Segmentation' button" << std::endl;
        return false;
    }

    if (!MapFacetAttribute<VertexGroup::Ptr>::is_defined(footprint, "buildings"))
    {
        Logger::warn("-") << "please first perform segmentation of the point cloud into buildings" << std::endl;
        return false;
    }
    MapFacetAttribute<VertexGroup::Ptr> buildings(footprint, "buildings");

    if (!pset->has_normals())
        PointSetNormals::estimate(pset);

    StopWatch t;
    t.start();

    int num = 0;
    ProgressLogger progress(footprint->size_of_facets());
    FOR_EACH_FACET_CONST(Map, footprint, it)
    {
        VertexGroup::Ptr g = buildings[it];
        if (!g)
            continue;
        std::vector<VertexGroup::Ptr> &roofs = g->children();
        unsigned int min_points = Method::min_points;
        num += extract_building_roof(pset, g, min_points);
        while (roofs.empty() && min_points > 6) // Liangliang: the number must be "> 6" to avoid infinite loops
        {
            num += extract_building_roof(pset, g,  min_points);
            min_points *= 0.75;
        }
        progress.next();
    }

    return num > 0;
}

PointSet *Reconstruction::create_roof_point_set(const PointSet *pset,
                                                const std::vector<VertexGroup::Ptr> &segments, VertexGroup *building)
{
    const std::vector<vec3> &points = pset->points();
    const std::vector<vec3> &normals = pset->normals();
    const std::vector<vec3> &colors = pset->colors();
    PointSet *new_pset = new PointSet;
    std::vector<unsigned int> full_vector = *building;
    std::set<unsigned int> full_set(full_vector.begin(), full_vector.end());
    std::set<unsigned int> planar_set, remaining_set;
    int count = 0;

    for (std::size_t i = 0; i < segments.size(); ++i)
    {
        VertexGroup *vg = segments[i];

        VertexGroup::Ptr group = new VertexGroup;
        group->set_point_set(new_pset);
        group->set_plane(vg->plane());
        group->set_color(vg->color());
        for (int j = 0; j < vg->size(); ++j)
        {
            unsigned int idx = vg->at(j);
            new_pset->points().push_back(points[idx]);

            if (pset->has_normals())
                new_pset->normals().push_back(normals[idx]);
            if (pset->has_colors())
                new_pset->colors().push_back(colors[idx]);

            group->push_back(count);
            planar_set.insert(idx);
            ++count;
        }
        new_pset->groups().push_back(group);
    }
    //add the remaining points.
    std::set_difference(full_set.begin(),
                        full_set.end(),
                        planar_set.begin(),
                        planar_set.end(),
                        inserter(remaining_set, remaining_set.begin()));

    for (auto iter = remaining_set.begin(); iter != remaining_set.end(); ++iter)
    {
        auto in_p = *iter;
        const vec3 &p = points[in_p];
        new_pset->points().push_back(p);
        if (pset->has_normals())
            new_pset->normals().push_back(normals[in_p]);
        if (pset->has_colors())
            new_pset->colors().push_back(colors[in_p]);
    }

    return new_pset;
}

PointSet *Reconstruction::create_projected_point_set(const PointSet *pset, const PointSet *roof)
{

    KdTreeSearch_var kdtree = new KdTreeSearch;
    kdtree->begin();
    // I need a 2D version of the point cloud
    auto z_min = roof->bbox().z_min(), z_max = roof->bbox().z_max();
    auto y_min = roof->bbox().y_min(), y_max = roof->bbox().y_max();
    auto x_min = roof->bbox().x_min(), x_max = roof->bbox().x_max();
    double avg_z = (z_max + z_min) * 0.5;
    x_min -= 1;
    y_min -= 1;
    x_max += 1;
    y_max += 1;
    std::vector<vec3> backup_points = pset->points();

    std::vector<vec3> points = pset->points();
    for (std::size_t i = 0; i < points.size(); ++i)
    {
        points[i].z = avg_z;
        kdtree->add_point(&points[i]);
    }
    kdtree->end();

    Polygon2d plg2d;
    Box3d box;
    std::vector<vec3> plg;
    plg.push_back(vec3(x_min, y_min, avg_z));
    plg.push_back(vec3(x_min, y_max, avg_z));
    plg.push_back(vec3(x_max, y_max, avg_z));
    plg.push_back(vec3(x_max, y_min, avg_z));

    for (std::size_t i = 0; i < plg.size(); ++i)
    {
        vec3 p = plg[i];
        plg2d.push_back(vec2(p.x, p.y));
        box.add_point(vec3(p.x, p.y, avg_z));
    }

    std::vector<unsigned int> nbs;
    double r = box.radius();
    kdtree->find_points_in_radius(box.center(), r * r, nbs);

    std::vector<unsigned char> inside(nbs.size(), 0);
#pragma omp parallel for
    for (int i = 0; i < nbs.size(); ++i)
    {
        unsigned int idx = nbs[i];
        vec2 p(points[idx].x, points[idx].y);
        if (Geom::point_is_in_polygon(plg2d, p))
        {
            inside[i] = 1;
        }
    }

    VertexGroup::Ptr g = new VertexGroup;
    for (int i = 0; i < nbs.size(); ++i)
    {
        if (inside[i])
        {
            g->push_back(nbs[i]);
        }
    }

    PointSet *new_pset = new PointSet;
    int count = 0;
    VertexGroup::Ptr group = new VertexGroup;
    group->set_point_set(new_pset);
    for (int j = 0; j < g->size(); ++j)
    {
        int idx = g->at(j);
        auto p = backup_points[idx];
        if (p.z < z_max)
        {
            new_pset->points().push_back(p);
            group->push_back(count);
            ++count;
        }
    }
    new_pset->groups().push_back(group);

    return new_pset;
}

// create a point set from a set of planar segments

bool is_simple_polygon(const Map::Facet *f)
{
    const Plane3d &plane = Geom::facet_plane(f);
    Polygon_2 plg;
    FacetHalfedgeConstCirculator cir(f);
    for (; !cir->end(); ++cir)
    {
        const vec3 &p = cir->halfedge()->vertex()->point();
        const vec2 &q = plane.to_2d(p);
        plg.push_back(to_cgal_point(q));
    }
    return plg.is_simple();
}


bool save_footprint(Map::Facet *footprint, const vec3& offset, const std::string& footprint_file_name) {
    // save footprint
    Polygon3d plg;
    Map::Halfedge* h = footprint->halfedge() ;
    do {
        plg.push_back(h->vertex()->point());
        h = h->next() ;
    } while(h != footprint->halfedge()) ;
    Map* footprint_mesh = Geom::copy_to_mesh(plg);
    footprint_mesh->set_offset(offset);
    bool status = MapIO::save(footprint_file_name, footprint_mesh);
    delete footprint_mesh;
    return status;
}


bool Reconstruction::reconstruct(PointSet *pset, Map *footprint, Map *result, LinearProgramSolver::SolverName solver_name, bool update_display)
{
    if (!pset) {
        Logger::warn("-") << "point cloud data does not exist" << std::endl;
        return false;
    }

    MapFacetAttribute<VertexGroup::Ptr> buildings(footprint, "buildings");

    int num_successful = 0;
    int num_compromised = 0;
    int num_failed = 0;

    StopWatch t;
    std::size_t num_complex_footprint = 0;
    ProgressLogger progress(footprint->size_of_facets());
    KdTreeSearch_var kdtree = new KdTreeSearch;
    kdtree->begin();

    int idx = 0;
    FOR_EACH_FACET(Map, footprint, it)
    {
        Logger::out("-") << "processing " << ++idx << "/" << footprint->size_of_facets() << " building..." << std::endl;

        const int length = std::to_string(footprint->size_of_facets()).length();
        std::stringstream ss;
        ss << std::setfill('0') << std::setw(length) << idx;
        const std::string index_string = ss.str();
        const std::string footprint_file_name  = Method::intermediate_dir + "/" + index_string + "_Footprint.obj";

        StopWatch t_single;

        VertexGroup::Ptr g = buildings[it];
        if (!g) {
            ++num_failed;
            if (!save_footprint(it, pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            Logger::err("-") << "no points falling within the footprint (reconstruction skipped)" << std::endl;
            continue;
        }

        //ensure the footprint is manifold
        if (!is_simple_polygon(it))
        {
            ++num_complex_footprint;
            ++num_failed;
            if (!save_footprint(it, pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            Logger::err("-") << "non-simple footprint polygon (reconstruction skipped)" << std::endl;
            continue;
        }

        std::vector<VertexGroup::Ptr> &roofs = g->children();
        PointSet::Ptr roof_pset = create_roof_point_set(pset, roofs, g);
        roof_pset->set_offset(pset->offset());
        if (roof_pset->groups().empty()) {
            ++num_failed;
            if (!save_footprint(it, pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            Logger::err("-") << "no roofs detected for the building (reconstruction skipped)" << std::endl;
            continue;
        }

        PointSet::Ptr image_pset = create_projected_point_set(pset, roof_pset);
        image_pset->set_offset(pset->offset());

        if (roof_pset->num_points() < 20) {
            ++num_failed;
            if (!save_footprint(it, pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            Logger::err("-") << "too few (" << roof_pset->num_points() << ") roof points (reconstruction skipped)" << std::endl;
            continue;
        }

        const auto line_segs = compute_line_segment(image_pset, roof_pset, it);

        int status = -1;
        Map *building = reconstruct_single_building(roof_pset, line_segs, it, solver_name, index_string, status);
        if (building) {
            Geom::merge_into_source(result, building);
            if (update_display) {
                Tessellator::invalidate();
                MeshRender::invalidate();
            }
            Logger::out("-") << "done. Time: " << t_single.time_string() << std::endl;
        }

        if (status == 1)        ++num_successful;
        else if (status == 0)   ++num_compromised;
        else                    ++num_failed;

        roofs.clear();
        progress.next();
    }

    if (num_complex_footprint > 0)
        Logger::warn("-") << "encountered " << num_complex_footprint << " non-simple footprint "
                          << (num_complex_footprint > 1 ? " polygons." : " polygon.") << std::endl;
    Logger::out("-") << "reconstruction done. "
        << num_successful << " succeeded, "
        << num_compromised << " compromised, "
        << num_failed << " failed. Total time: " << t.time_string() << std::endl;
    result->set_offset(pset->offset());

    // delete intermediate directory if the reconstruction was successful
    if (num_failed == 0 && num_compromised == 0 && FileUtils::is_directory(Method::intermediate_dir)) {
        if (!FileUtils::delete_directory(Method::intermediate_dir))
            Logger::err("-") << "failed to delete intermediate directory: " << Method::intermediate_dir << std::endl;
    }

    // successful if at one model was reconstructed
    return (num_successful + num_compromised > 0);
}

std::vector<std::vector<int>> Reconstruction::compute_height_field(PointSet *pset, Map::Facet *footprint)
{
    std::vector<vec3> original_points = pset->points();
    std::vector<K::Point_3> result;
    int num = original_points.size();
    for (std::size_t i = 0; i < num; i++)
    {
        vec3 point1 = original_points[i];
        K::Point_3 p(point1.x, point1.y, point1.z); // z stores the height of projection
        result.push_back(p);
    }
    Box3d box = pset->bbox();
    double x_max = box.x_max(), y_max = box.y_max(), x_min = box.x_min(), y_min = box.y_min();
    Delaunay_triangulation dt(result.begin(), result.end());

    // 2d vision of footprint
    Polygon2d plg;
    FacetHalfedgeCirculator fcir(footprint);
    for (; !fcir->end(); ++fcir)
    {
        vec3 q = fcir->halfedge()->vertex()->point();
        const vec2 r(q.x, q.y);
        plg.push_back(r);
    }

    //set the pixel size of the height map, a larger value for the sparser or noisy point set, usually within (0.15, 0.3).
    double pixel_size = Method::pixel_size;
    int in_x = (x_max - x_min) / pixel_size, in_y = (y_max - y_min) / pixel_size;
    width_ = ogf_max(in_x, in_y);
    height_ = width_;
    int image_width = width_, image_height = height_;
    std::vector<std::vector<double>> image(image_width, std::vector<double>(image_height, -1));
    double delta_x = (x_max - x_min) / (image_width), delta_y = (y_max - y_min) / (image_height);
    double delta_res = ogf_max(delta_x, delta_y);
    image_y_min = y_min;
    image_x_min = x_min;
    image_delta_res = delta_res;
    double image_zmin = 1e20, image_zmax = 0;

    for (int j = 0; j < image_width; ++j)
    {
        for (int k = 0; k < image_width; ++k)
        {
            FT x = image_x_min + (k) * image_delta_res;
            FT y = image_y_min + (image_width - j - 1) * image_delta_res;
            Point_3d query_p(x, y, 0);
            vec2 q_p(CGAL::to_double(x), CGAL::to_double(y));
            if (Geom::point_is_in_polygon(plg, q_p))// ensure the pixel point is inside  the footprint
            {
                Face_handle fh = dt.locate(query_p);
                auto pt0 = fh->vertex(0)->point();
                auto pt1 = fh->vertex(1)->point();
                auto pt2 = fh->vertex(2)->point();
                K::Plane_3 pl(pt0, pt1, pt2);
                K::Vector_3 dir(0, 0, 1);
                K::Line_3 l(query_p, dir);
                CGAL::Object lp = CGAL::intersection(pl, l);
                if (const Point_3d *pt = CGAL::object_cast<Point_3d>(&lp))
                {
                    auto height = pt->z();
                    image[j][k] = height;
                    if (height > image_zmax)
                        image_zmax = height;
                    if (height < image_zmin)
                        image_zmin = height;
                }
            }

        }

    }

    double delta_z = 255. / (image_zmax - image_zmin);
    std::vector<std::vector<int>> im(width_, std::vector<int>(height_, 255));
    for (int i = 0; i < width_; i++)
    {
        for (int j = 0; j < height_; j++)
        {
            auto n = image[i][j];
            if (n == -1)
            {
                im[i][j] = -1;
            } else
            {
                im[i][j] = n * delta_z - delta_z * image_zmin;
            }
        }
    }
    return im;

}

std::vector<std::vector<int>> Reconstruction::detect_height_jump(PointSet *pset,
                                                                 Map::Facet *footprint,
                                                                 double min_height, double max_height)
{
    std::vector<std::vector<int>> im = compute_height_field(pset, footprint);
    auto pts = pset->points();
    FacetHalfedgeCirculator cir(footprint);
    Map::Halfedge *h = cir->halfedge();
    auto ht = h->vertex()->point().z;

    int sp = width_;
    std::vector<std::vector<int >> adata(im);
    cv::Mat image3(sp, sp, CV_8UC1, cv::Scalar(0));
    for (int i = 0; i < sp; i++)
    {
        for (int j = 0; j < sp; j++)
        {
            if (adata[i][j] != -1)
            {
                float depth = adata[i][j];
                if (depth < 10)
                {
                    depth = 10;

                }
                if (depth > 245)
                {
                    depth = 245;
                }
                cv::Vec3b d(depth, depth, depth);
                image3.at<uchar>(i, j) = depth;
            }
        }
    }
    cv::Mat out1, edge;
    int k1 = (sp - 20) * 0.03;
    int kernel_size = std::max(k1, 3);
    cv::Mat element = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(kernel_size, kernel_size));
    cv::morphologyEx(image3, out1, 3, element);

    int low_threshold = (2.0) * 255 / (max_height - ht);
    int high_threshold = (min_height - ht) * 255 / (max_height - ht);
    high_threshold = std::max(high_threshold, 2 * low_threshold);
//	std::cout << "low: " << low_threshold << std::endl;
//	std::cout << "high: " << high_threshold << std::endl;
    cv::Canny(out1, edge, low_threshold, high_threshold);
    std::vector<std::vector<int>> point(width_, std::vector<int>(width_, 0));
    for (std::size_t i = 0; i < sp; i++)
    {
        for (std::size_t j = 0; j < sp; j++)
        {
            if (edge.at<uchar>(i, j) > 0)
            {
                point[i][j] = 1;
            }
        }
    }

    return point;
}


std::vector<vec3> Reconstruction::compute_line_segment(PointSet *seg_pset,
                                                       PointSet *roof_pset,
                                                       Map::Facet *footprint)
{
    std::vector<std::vector<int>> edge_point;
    std::vector<vec3> line_segments;
    if (roof_pset->points().size() > 70)
    {
        std::vector<VertexGroup::Ptr> &groups = roof_pset->groups();
        const std::vector<vec3> &roofpoints = roof_pset->points();
        std::vector<vec3> boundary_edge;
        double min_height = 1e10;
        double max_height = -1e10;

        std::vector<double> height_seq;
        for (std::size_t i = 0; i < groups.size(); ++i)
        {
            VertexGroup *g = groups[i];
            const Plane3d &plane = g->plane();
            if (std::abs(plane.normal().z) < 0.3f)
                continue;
            auto rf = g->point_set()->points();
            double avg_z = 0.;
            vec3 cen(0, 0, 0);
            std::size_t num_input = g->size();
            for (std::size_t i = 0; i < num_input; ++i)
            {
                int idx = g->at(i);
                const vec3 &p = rf[idx];
                if (p.z > max_height)
                {
                    max_height = p.z;
                }
                cen += p;

            }
            cen /= num_input;
            height_seq.push_back(cen.z);
        }

        std::sort(height_seq.begin(), height_seq.end());
        FacetHalfedgeCirculator cir(footprint);
        Map::Halfedge *h = cir->halfedge();
        auto foot_height = h->vertex()->point().z;
        for (int j = 0; j < height_seq.size(); ++j)
        {
            auto height_c = height_seq[j];
            if (height_c - foot_height > 1.0)
            {
                min_height = height_c;
                break;
            }
        }
        if (min_height > 1e5)
        {
            min_height = foot_height + 1;
        }
        edge_point = detect_height_jump(seg_pset, footprint, min_height, max_height);
        FT tolerance = 2.0;
        Otr2_edge_sim otr2(image_x_min, image_y_min, image_delta_res);
        line_segments = otr2.edge_simplify(edge_point, footprint, tolerance);
    }
    return line_segments;
}


// 'status' returns one of the following values:
//      1: successful
//      0: compromised (due to, e.g., too complex, detected inner wall excluded)
//     -1: failed (due to, e.g., insufficient data and roofs not detected, solver timeout).
Map *Reconstruction::reconstruct_single_building(PointSet *roof_pset,
                                                 const std::vector<vec3>& line_segments,
                                                 Map::Facet *footprint,
                                                 LinearProgramSolver::SolverName solver_name,
                                                 const std::string& index_string,
                                                 int& status)
{
    status = -1; // default to failed

    if (roof_pset->groups().empty())  {
        Logger::warn("-") << "planar segments do not exist" << std::endl;
        return nullptr;
    }

    const std::string footprint_file_name  = Method::intermediate_dir + "/" + index_string + "_Footprint.obj";

    // The faces of the final model (the selected roof faces plus the walls
    // and the floor closing them towards the ground) are collected as plain
    // polygons within the scope below and assembled into a fresh mesh
    // afterwards. The scope matters: HypothesisGenerator, PolyFitInfo and
    // FaceSelection all hold attribute handles bound to the candidate-face
    // map, so that map can only be deleted after all three are gone.
    std::vector<Polygon3d> final_faces;
    std::vector<Color> final_colors;
    Map* hypothesis = nullptr;
    bool success = false;
    {
        // refine planes
        HypothesisGenerator hypo(roof_pset);
        hypo.refine_planes();

        // generate candidate faces
        PolyFitInfo polyfit_info;
        hypothesis = hypo.generate(&polyfit_info, footprint, line_segments);
        if (!hypothesis) {
            if (!save_footprint(footprint, roof_pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            return nullptr;
        }

        // in case huge number of candidate faces, we may skip the reconstruction (because no solver can solve the involved
        // optimization problem within a reasonable time window).
        if (hypothesis->size_of_facets() > Method::max_allowed_candidate_faces) {
            // save footprint
            if (!save_footprint(footprint, roof_pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
            // save detected lines
            const std::string line_segments_file_name = Method::intermediate_dir + "/" + index_string + "_DetectedLineSegments.xyz";
            std::ofstream output(line_segments_file_name.c_str());
            if (output.fail())
                Logger::err("-") << "could not create file for saving: " << line_segments_file_name;
            else {
                for (auto p: line_segments)
                    output << p << std::endl;
            }

            int initial_num_candidate_faces = hypothesis->size_of_facets();
            // we may compromise: exclude the detected vertical planes and use only those derived from the footprint.
            delete hypothesis;
            std::vector<vec3> detected_line_segments = {};
            hypothesis = hypo.generate(&polyfit_info, footprint, detected_line_segments);
            if (hypothesis->size_of_facets() > Method::max_allowed_candidate_faces) { // still too many
                Logger::err("-") << "too many candidate faces (" << initial_num_candidate_faces << " -> " << hypothesis->size_of_facets() << " by excluding detected lines). Reconstruction skipped, or it would take too much time" << std::endl;
                status = -1;
                return nullptr;
            }
            else {
                Logger::warn("-") << "too many candidate faces (" << initial_num_candidate_faces << " -> " << hypothesis->size_of_facets() << " by excluding detected lines). Reconstruction compromised" << std::endl;
                status = 0;
            }
        }

        std::vector<Plane3d *> v = hypo.get_vertical_planes();
        // generate quality measures
        polyfit_info.generate(roof_pset, hypothesis, v, false);

        FaceSelection selector(roof_pset, hypothesis);
        success = selector.optimize(&polyfit_info, footprint, v, solver_name);

        if (success) {
            // the selected roof faces...
            MapFacetAttribute<Color> color(hypothesis, "color");
            FOR_EACH_FACET(Map, hypothesis, it) {
                final_faces.push_back(it->to_polygon());
                final_colors.push_back(color[it]);
            }
            // ... plus the walls and the floor closing them to the ground
            // (the floor comes from the projected roof boundary, so the
            // footprint polygon is no longer merged into the model)
            const std::size_t num_roof_faces = final_faces.size();
            extrude_boundary_to_ground(hypothesis, Geom::facet_plane(footprint), final_faces);
            for (std::size_t i = num_roof_faces; i < final_faces.size(); ++i)
                final_colors.push_back(random_color());
        }
        else {
            if (!save_footprint(footprint, roof_pset->offset(), footprint_file_name))
                Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;

            const std::string candidate_faces_file_name = Method::intermediate_dir + "/" + index_string + "_Failed_JustCandidateFaces.obj";
            hypothesis->set_offset(roof_pset->offset());
            MapIO::save(candidate_faces_file_name, hypothesis);
            Logger::err("-") << "reconstruction failed (in face selection)" << std::endl;
        }
    } // attribute handles of PolyFitInfo and FaceSelection unbind here
    delete hypothesis;

    if (!success) {
        status = -1;
        return nullptr;
    }

    bool closed = false;
    Map* model = build_finalized_mesh(final_faces, final_colors, closed);
    if (!model) {
        status = -1;
        if (!save_footprint(footprint, roof_pset->offset(), footprint_file_name))
            Logger::err("-") << "failed to save footprint as mesh into file: " << footprint_file_name << std::endl;
        return nullptr;
    }
    if (!closed)
        Logger::warn("-") << "reconstructed model is not watertight" << std::endl;

    if (status == 0) { // if known to be compromised
        const std::string reconstruction_file_name = Method::intermediate_dir + "/" + index_string + "_Compromised_Result.obj";
        model->set_offset(roof_pset->offset());
        MapIO::save(reconstruction_file_name, model);
    }
    else
        status = 1; // if reached here, then successful
    return model;
}

namespace {

// exact-coordinate helpers: all wall/floor points at the same location are
// produced by the same arithmetic, so bitwise comparison is sufficient
inline bool same_point(const vec3& p, const vec3& q)
{
    return p.x == q.x && p.y == q.y && p.z == q.z;
}

} // namespace

// Collects the walls and the floor that close the selected roof surface
// towards the ground. Nothing is added to 'model'; the collected polygons
// are combined with the roof faces by build_finalized_mesh (which merges
// vertices with identical coordinates), so the closure only needs to be
// exact geometrically:
//  - one wall is emitted per boundary edge, so no assumption is made about
//    the (inconsistent) orientations of the candidate faces;
//  - the floor is a constrained triangulation of the projected boundary
//    edges (odd-even rule), so every wall-bottom vertex is a floor vertex -
//    the footprint polygon with its unsplit edges is not involved (issue #21);
//  - wall bottoms follow the sub-constraint chains of the triangulation, so
//    overlapping projections stay conforming;
//  - vertical wall sides are split at every roof-boundary height occurring at
//    the same location, which closes the slits at height jumps on the
//    boundary (there, the connecting vertical strip has zero width and only
//    exists as edges).
void Reconstruction::extrude_boundary_to_ground(Map *model, const Plane3d &ground,
                                                std::vector<Polygon3d> &closure_faces)
{
    MapHalfedgeAttribute<bool> is_boundary(model, "is_boundary");
    std::vector<Map::Halfedge*> boundary;
    FOR_EACH_HALFEDGE(Map, model, it)
    {
        if (is_boundary[it])
            boundary.push_back(&*it);
    }
    if (boundary.empty())
        return;

    typedef std::pair<double, double> XY;

    // all roof-boundary heights per ground location, for splitting the
    // vertical wall sides
    std::map<XY, std::set<double> > heights_at;
    for (Map::Halfedge* h : boundary)
    {
        const vec3& a = h->vertex()->point();
        const vec3& b = h->opposite()->vertex()->point();
        heights_at[XY(a.x, a.y)].insert(a.z);
        heights_at[XY(b.x, b.y)].insert(b.z);
    }

    // the floor: a constrained triangulation of the projected boundary edges
    typedef CGAL::Triangulation_vertex_base_2<K>                      Vb;
    typedef CGAL::Constrained_triangulation_face_base_2<K>            Fb;
    typedef CGAL::Triangulation_data_structure_2<Vb, Fb>              TDS;
    typedef CGAL::Constrained_Delaunay_triangulation_2<K, TDS, CGAL::Exact_predicates_tag> CDT_base;
    typedef CGAL::Constrained_triangulation_plus_2<CDT_base>          CDT;

    CDT cdt;
    std::map<XY, vec3> ground_point;                       // exact 2D -> 3D
    std::vector<Map::Halfedge*> walls;
    for (Map::Halfedge* h : boundary)
    {
        const vec3& a = h->vertex()->point();
        const vec3& b = h->opposite()->vertex()->point();
        const vec3 c = ground.projection(b);
        const vec3 d = ground.projection(a);
        if (same_point(c, d))   // vertical boundary edge; no wall, no width
            continue;
        ground_point[XY(c.x, c.y)] = c;
        ground_point[XY(d.x, d.y)] = d;
        // Note: the returned Constraint_id is deliberately not used. It is
        // null when the segment is absorbed by an existing collinear
        // constraint (overlapping projections do occur, e.g. below roof
        // overhangs), so the wall bottoms are recovered geometrically below
        // instead of through the constraint hierarchy.
        cdt.insert_constraint(K::Point_2(c.x, c.y), K::Point_2(d.x, d.y));
        walls.push_back(h);
    }
    if (walls.empty())
        return;

    std::unordered_map<CDT::Face_handle, bool> in_domain_map;
    boost::associative_property_map<std::unordered_map<CDT::Face_handle, bool> >
        in_domain(in_domain_map);
    CGAL::mark_domain_in_triangulation(cdt, in_domain);

    // constrained triangulations may create vertices beyond the input points
    // (at crossing constraints); those fall back to projecting onto the ground
    auto lift = [&](auto v) -> vec3 {
        const double x = CGAL::to_double(v->point().x());
        const double y = CGAL::to_double(v->point().y());
        auto pos = ground_point.find(XY(x, y));
        if (pos != ground_point.end())
            return pos->second;
        return ground.projection(vec3(x, y, 0));
    };

    // the walls
    for (Map::Halfedge* h : walls)
    {
        /*
        b_______a
        |       |
        |       |
        |_______|
        c       d
        */
        const vec3& a = h->vertex()->point();
        const vec3& b = h->opposite()->vertex()->point();
        const vec3 c = ground.projection(b);
        const vec3 d = ground.projection(a);

        Polygon3d face;
        face.push_back(a);
        face.push_back(b);
        // down the side below b: split at intermediate roof-boundary heights
        {
            const std::set<double>& zs = heights_at[XY(b.x, b.y)];
            for (auto it = zs.rbegin(); it != zs.rend(); ++it)
            {
                if (*it < b.z && *it > c.z)
                    face.push_back(vec3(b.x, b.y, *it));
            }
        }
        // Along the bottom from c to d, including every triangulation vertex
        // lying on the segment: those are exactly the points where the floor
        // triangles subdivide the wall bottom (sub-constraints, overlapping
        // collinear constraints, and constraint crossings alike).
        {
            const K::Point_2 c2(c.x, c.y), d2(d.x, d.y);
            std::vector<std::pair<double, vec3> > bottom;
            for (auto vit = cdt.finite_vertices_begin(); vit != cdt.finite_vertices_end(); ++vit)
            {
                const K::Point_2& p2 = vit->point();
                if (!CGAL::collinear(c2, p2, d2))
                    continue;
                if (!CGAL::collinear_are_ordered_along_line(c2, p2, d2))
                    continue;
                const double t = CGAL::to_double((p2 - c2) * (d2 - c2));
                bottom.push_back(std::make_pair(t, lift(vit)));
            }
            std::sort(bottom.begin(), bottom.end(),
                      [](const std::pair<double, vec3>& u, const std::pair<double, vec3>& v)
                      { return u.first < v.first; });
            for (const auto& p : bottom)
                face.push_back(p.second);
        }
        // up the side below a
        {
            const std::set<double>& zs = heights_at[XY(a.x, a.y)];
            for (auto it = zs.begin(); it != zs.end(); ++it)
            {
                if (*it > d.z && *it < a.z)
                    face.push_back(vec3(a.x, a.y, *it));
            }
        }
        closure_faces.push_back(face);
    }

    // the floor
    for (auto fit = cdt.finite_faces_begin(); fit != cdt.finite_faces_end(); ++fit)
    {
        if (!get(in_domain, fit))
            continue;
        Polygon3d face;
        for (int i = 0; i < 3; ++i)
            face.push_back(lift(fit->vertex(i)));
        closure_faces.push_back(face);
    }
}

Map *Reconstruction::generate_footprint(PointSet *pset)
{
    //get the alpha shape of the point set
    auto alpha_boundary = AlphaShapeBoundary::apply(pset, 1.5);
    const double footprint_height = pset->bbox().z_min();

    Map* footprint = new Map;
    MapBuilder builder(footprint);
    builder.begin_surface();
    builder.begin_facet();
    int ind=0;
    for (int i = 0; i < alpha_boundary.size(); ++i)
    {
        auto p=alpha_boundary[i];
        builder.add_vertex(vec3(p.x, p.y, footprint_height));
        builder.add_vertex_to_facet(ind);
        ++ind;
    }
    builder.end_facet();
    builder.end_surface();

    footprint->set_offset(pset->offset());
    footprint->set_name(FileUtils::replace_extension(pset->name(), "obj"));
    return footprint;
}



#include <CGAL/Polyline_simplification_2/simplify.h>
namespace PS = CGAL::Polyline_simplification_2;

typedef CGAL::Polygon_2<Kernel>              Polygon_2;
typedef PS::Stop_above_cost_threshold        Stop;
typedef PS::Squared_distance_cost            Cost;

void Reconstruction::footprint_simplification(Map* footprint) const{
    Map tmp_footprint;

    MapBuilder builder(&tmp_footprint);
    builder.begin_surface();

    int ind=0;
    FOR_EACH_FACET_CONST(Map, footprint, it) {
        const Polygon3d &plg = it->to_polygon();
        double z = plg[0].z;

        Polygon_2 plg2d;
        for (std::size_t i = 0; i < plg.size(); ++i) {
            const vec3 &p = plg[i];
            plg2d.push_back(Point_2(p.x, p.y));
        }
        const auto& bbox = plg2d.bbox();
        const auto max_allowed_error = std::min(bbox.x_span(), bbox.y_span()) / 50.0;

        std::stringstream ss;
        ss << "footprint simplified: " << plg2d.size() << " -> ";
        Cost cost;
        plg2d = PS::simplify(plg2d, cost, Stop(max_allowed_error));
        ss << plg2d.size();
        Logger::out("-") << ss.str() << std::endl;
        if (plg2d.is_counterclockwise_oriented())
            plg2d.reverse_orientation();

        builder.begin_facet();
        for (std::size_t i = 0; i < plg2d.size(); ++i) {
            const auto& p = plg2d[i];
            builder.add_vertex(vec3(p.x(), p.y(), z));
            builder.add_vertex_to_facet(ind);
            ++ind;
        }
        builder.end_facet();
    }
    builder.end_surface();

    // update the footprint
    footprint->clear();
    Geom::merge_into_source(footprint, &tmp_footprint);

    const std::string file_name = Method::intermediate_dir + "/" + FileUtils::base_name(footprint->name()) + "_SimplifiedFootPrint.obj";
    MapIO::save(file_name, footprint);
    Logger::out("-") << "simplified footprint data saved to '" << file_name << "'" << std::endl;
}
