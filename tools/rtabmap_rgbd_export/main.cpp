// Decode recorded RGB-D with RTAB-Map itself (including RVL depth).
// The database is opened read-only and only the supplied final graph IDs export.
#include <rtabmap/core/DBDriver.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/utilite/ULogger.h>
#include <opencv2/imgcodecs.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>

void writeDepth(const std::string &path, const cv::Mat &depth) {
    // NumPy v1, little-endian float32, row-major, in meters.
    const uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char *>(&endian) != 1)
        throw std::runtime_error("Little-endian host required");
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
        std::to_string(depth.rows) + ", " + std::to_string(depth.cols) + "), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    const uint16_t length = header.size();
    out.write(reinterpret_cast<const char *>(&length), 2);
    out.write(header.data(), header.size());
    for (int r = 0; r < depth.rows; ++r) {
        for (int c = 0; c < depth.cols; ++c) {
            float value = depth.type() == CV_16UC1 ?
                depth.at<uint16_t>(r,c) * .001f : depth.at<float>(r,c);
            if (!std::isfinite(value) || value <= 0)
                value = std::numeric_limits<float>::quiet_NaN();
            out.write(reinterpret_cast<const char *>(&value), sizeof(value));
        }
    }
    if (!out) throw std::runtime_error("Failed to save " + path);
}

int main(int argc, char **argv) {
    try {
        if (argc != 4) throw std::runtime_error("usage: rgbd_export database ids.txt output_directory");
        ULogger::setLevel(ULogger::kWarning);
        std::unique_ptr<rtabmap::DBDriver> db(rtabmap::DBDriver::create());
        if (!db->openConnection(argv[1], false, true))
            throw std::runtime_error("Cannot open database read-only");
        std::ifstream ids(argv[2]);
        if (!ids) throw std::runtime_error("Cannot read node IDs");
        int id, count = 0;
        while (ids >> id) {
            if (id <= 0) throw std::runtime_error("Invalid node ID");
            rtabmap::SensorData data;
            db->getNodeData(id, data, true, false, false, false);
            cv::Mat rgb, depth;
            data.uncompressData(&rgb, &depth);
            if (rgb.empty() || depth.empty() || rgb.size() != depth.size() ||
                (depth.type() != CV_16UC1 && depth.type() != CV_32FC1))
                throw std::runtime_error("Missing or unsupported aligned RGB-D at node " + std::to_string(id));
            const std::string root = std::string(argv[3]) + "/";
            if (!cv::imwrite(root + "rgb/" + std::to_string(id) + ".png", rgb))
                throw std::runtime_error("Failed to save RGB");
            writeDepth(root + "depth/" + std::to_string(id) + ".npy", depth);
            if (++count % 100 == 0) std::cout << "Exported " << count << " keyframes" << std::endl;
        }
        if (!ids.eof() || !count) throw std::runtime_error("Invalid/empty node list");
        db->closeConnection(false);
        std::cout << "Exported " << count << " keyframes (read-only DB)" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
