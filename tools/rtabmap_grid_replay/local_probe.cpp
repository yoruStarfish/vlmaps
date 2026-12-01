// Diagnostic stage replay. DB access is explicitly read-only; no map is saved.
#include <rtabmap/core/DBDriver.h>
#include <rtabmap/core/LocalGridMaker.h>
#include <rtabmap/core/util3d.h>
#include <rtabmap/utilite/ULogger.h>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char **argv) {
    try {
        if (argc < 5) throw std::runtime_error("usage: probe database parameters.txt output-prefix node-id...");
        ULogger::setLevel(ULogger::kWarning);
        rtabmap::ParametersMap params;
        std::ifstream parameters(argv[2]);
        std::string line;
        while (std::getline(parameters, line)) {
            auto sep = line.find('=');
            if (sep == std::string::npos) throw std::runtime_error("Invalid parameter line");
            params[line.substr(0, sep)] = line.substr(sep+1);
        }
        if (!params.count("Grid/CellSize")) throw std::runtime_error("Missing grid parameters");
        std::unique_ptr<rtabmap::DBDriver> db(rtabmap::DBDriver::create());
        if (!db->openConnection(argv[1], false, true)) throw std::runtime_error("Cannot open DB read-only");
        for (int arg = 4; arg < argc; ++arg) {
            const int id = std::stoi(argv[arg]);
            std::unique_ptr<rtabmap::Signature> node(db->loadSignature(id));
            if (!node) throw std::runtime_error("Missing node");
            db->loadNodeData(*node, true, false, false, false);
            node->sensorData().uncompressData();
            const auto &data = node->sensorData();
            if (data.cameraModels().size() != 1 || data.depthRaw().empty())
                throw std::runtime_error("Require one calibrated depth camera");
            const std::string prefix = std::string(argv[3]) + std::to_string(id);
            cv::imwrite(prefix + "_depth.png", data.depthRaw());
            cv::FileStorage metadata(prefix + "_metadata.xml", cv::FileStorage::WRITE);
            metadata << "K" << data.cameraModels()[0].K();
            metadata << "camera_to_base" << data.cameraModels()[0].localTransform().dataMatrix();
            metadata << "pose" << node->getPose().dataMatrix();
            metadata.release();
            const std::vector<std::pair<std::string, rtabmap::ParametersMap>> variants = {
                {"baseline", {}},
                {"no_normals", {{"Grid/NormalsSegmentation", "false"}}},
                {"cluster_one", {{"Grid/MinClusterSize", "1"}}},
                {"no_voxel", {{"Grid/PreVoxelFiltering", "false"}}},
                {"decimation_one", {{"Grid/DepthDecimation", "1"}}},
                {"no_flat", {{"Grid/FlatObstacleDetected", "false"}}},
                {"no_ray", {{"Grid/RayTracing", "false"}}},
                {"grid_3d", {{"Grid/3D", "true"}, {"Grid/RayTracing", "false"}}},
            };
            for (const auto &variant : variants) {
                auto active = params;
                for (const auto &p : variant.second) active[p.first] = p.second;
                rtabmap::LocalGridMaker maker(active);
                cv::Mat ground, obstacles, empty;
                cv::Point3f viewpoint;
                maker.createLocalMap(*node, ground, obstacles, empty, viewpoint);
                cv::FileStorage result(prefix + "_" + variant.first + ".xml", cv::FileStorage::WRITE);
                result << "ground" << ground << "obstacles" << obstacles << "empty" << empty;
                result.release();
            }
            // Segment the same depth cloud and export point labels before 2D
            // projection/ray tracing. rangeMax=0 matches the ray-tracing path.
            pcl::IndicesPtr indices(new std::vector<int>);
            auto cloud = rtabmap::util3d::cloudFromSensorData(data,
                std::stoi(params.at("Grid/DepthDecimation")), 0.f,
                std::stof(params.at("Grid/RangeMin")), indices.get());
            auto t = data.cameraModels()[0].localTransform();
            cv::Point3f view(t.x(), t.y(), t.z());
            pcl::IndicesPtr ground, obstacle, flat;
            rtabmap::LocalGridMaker maker(params);
            auto segmented = maker.segmentCloud<pcl::PointXYZ>(cloud, indices, node->getPose(),
                                                               view, ground, obstacle, &flat);
            std::vector<int> labels(segmented->size(), 0);
            for (int i : *ground) labels.at(i) = 1;
            for (int i : *obstacle) labels.at(i) = 2;
            for (int i : *flat) labels.at(i) = 3;
            std::ofstream csv(prefix + "_segmented.csv");
            csv << "x,y,z,label\n";
            for (size_t i = 0; i < segmented->size(); ++i) {
                const auto &p = segmented->at(i);
                csv << p.x << ',' << p.y << ',' << p.z << ',' << labels[i] << '\n';
            }
            std::cout << "Probed node " << id << std::endl;
        }
        db->closeConnection(false);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
