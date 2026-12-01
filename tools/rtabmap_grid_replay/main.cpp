// Offline assembly using the installed RTAB-Map implementation, not a Python approximation.
#include <rtabmap/core/LocalGrid.h>
#include <rtabmap/core/Version.h>
#include <rtabmap/core/global_map/OccupancyGrid.h>
#include <rtabmap/core/util3d_transforms.h>
#include <rtabmap/utilite/ULogger.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template<typename T> T read(std::istream &in) {
    T value;
    if (!in.read(reinterpret_cast<char *>(&value), sizeof(T)))
        throw std::runtime_error("Truncated grid payload");
    return value;
}
std::string readString(std::istream &in) {
    const auto size = read<uint32_t>(in);
    if (size > 1000000) throw std::runtime_error("Invalid string size");
    std::string value(size, '\0');
    if (!in.read(&value[0], size)) throw std::runtime_error("Truncated string");
    return value;
}
cv::Mat readMat(std::istream &in) {
    const auto rows = read<int32_t>(in), cols = read<int32_t>(in), type = read<int32_t>(in);
    const auto bytes = read<uint64_t>(in);
    if (rows == 0 && cols == 0 && bytes == 0) return cv::Mat();
    if (rows != 1 || cols < 0 || cols > 10000000 || CV_MAT_DEPTH(type) != CV_32F
        || CV_MAT_CN(type) < 2 || CV_MAT_CN(type) > 7)
        throw std::runtime_error("Invalid local cell matrix");
    cv::Mat mat(rows, cols, type);
    if (bytes != mat.total() * mat.elemSize()) throw std::runtime_error("Invalid matrix bytes");
    if (!in.read(reinterpret_cast<char *>(mat.data), bytes))
        throw std::runtime_error("Truncated cell matrix");
    return mat;
}
template<typename T> void write(std::ostream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

int main(int argc, char **argv) {
    try {
        if (argc != 4 && argc != 5) throw std::runtime_error("usage: helper input.bin output.bin batch|incremental|batch-no-free [canvas.bin]");
        const bool incremental = std::string(argv[3]) == "incremental";
        const bool noFree = std::string(argv[3]) == "batch-no-free";
        if (!incremental && !noFree && std::string(argv[3]) != "batch") throw std::runtime_error("Unknown mode");
        if (incremental && argc == 5) throw std::runtime_error("A fixed canvas requires batch assembly");
        ULogger::setLevel(ULogger::kWarning);
        std::ifstream input(argv[1], std::ios::binary);
        char magic[8];
        if (!input.read(magic, 8) || std::string(magic, 8) != std::string("RGRID01\0", 8))
            throw std::runtime_error("Invalid grid payload magic");
        rtabmap::ParametersMap parameters;
        auto count = read<uint32_t>(input);
        if (count > 10000) throw std::runtime_error("Too many parameters");
        for (uint32_t i = 0; i < count; ++i) {
            const std::string key = readString(input), value = readString(input);
            parameters[key] = value;
        }
        rtabmap::LocalGridCache cache;
        rtabmap::OccupancyGrid grid(&cache, parameters);
        // Keep the same map lattice for controlled ablations. Only dimensions
        // and origin are used: every canvas pixel is reset to unknown.
        if (argc == 5) {
            std::ifstream canvas(argv[4], std::ios::binary);
            char header[8];
            if (!canvas.read(header, 8) || std::string(header, 8) != std::string("RMAP001\0", 8))
                throw std::runtime_error("Invalid canvas header");
            const int rows = read<int32_t>(canvas), cols = read<int32_t>(canvas);
            const float x = read<float>(canvas), y = read<float>(canvas), resolution = read<float>(canvas);
            if (rows <= 0 || cols <= 0 || rows > 10000 || cols > 10000 || resolution != grid.getCellSize())
                throw std::runtime_error("Invalid canvas metadata");
            // setMap requires a nonempty pose map. A negative sentinel keeps
            // the unknown canvas but does not mark any real node assembled.
            grid.setMap(cv::Mat(rows, cols, CV_8SC1, cv::Scalar(-1)), x, y, resolution,
                        {{-1, rtabmap::Transform::getIdentity()}});
        }
        std::map<int, rtabmap::Transform> poses;
        struct Evidence {int id; rtabmap::Transform pose; cv::Mat ground, obstacles, empty;};
        std::vector<Evidence> evidence;
        count = read<uint32_t>(input);
        if (count == 0 || count > 1000000) throw std::runtime_error("Invalid pose count");
        for (uint32_t i = 0; i < count; ++i) {
            const auto id = read<int32_t>(input);
            cv::Mat pose(3, 4, CV_32FC1);
            if (!input.read(reinterpret_cast<char *>(pose.data), 48))
                throw std::runtime_error("Truncated pose");
            const float cellSize = read<float>(input);
            cv::Point3f view;
            view.x = read<float>(input); view.y = read<float>(input); view.z = read<float>(input);
            cv::Mat ground = readMat(input), obstacles = readMat(input), empty = readMat(input);
            if (id <= 0 || poses.count(id)) throw std::runtime_error("Invalid/duplicate node ID");
            poses.emplace(id, rtabmap::Transform(pose));
            cache.add(id, noFree ? cv::Mat() : ground, obstacles,
                      noFree ? cv::Mat() : empty, cellSize, view);
            evidence.push_back({id, rtabmap::Transform(pose), noFree?cv::Mat():ground,
                                obstacles, noFree?cv::Mat():empty});
            if (incremental) grid.update(poses);
        }
        if (!incremental) grid.update(poses);
        float xMin = 0, yMin = 0;
        const cv::Mat map = grid.getMap(xMin, yMin);
        if (map.empty() || map.type() != CV_8SC1) throw std::runtime_error("No assembled map");
        std::ofstream output(argv[2], std::ios::binary);
        output.write("RMAP001\0", 8);
        write<int32_t>(output, map.rows); write<int32_t>(output, map.cols);
        write<float>(output, xMin); write<float>(output, yMin);
        write<float>(output, grid.getCellSize());
        for (int row = 0; row < map.rows; ++row)
            output.write(reinterpret_cast<const char *>(map.ptr(row)), map.cols);
        if (!output) throw std::runtime_error("Failed to save assembled map");
        // Export native posterior plus independent per-frame support counts.
        // Many pixels within one frame count as one vote; occupied wins if
        // hit and empty endpoints rasterize into the same global cell.
        float probX=0,probY=0;
        cv::Mat probability=grid.getProbMap(probX,probY);
        if (probability.size()!=map.size() || probX!=xMin || probY!=yMin)
            throw std::runtime_error("Probability map uses a different lattice");
        cv::Mat hitFrames(map.size(),CV_32SC1,cv::Scalar(0));
        cv::Mat freeFrames(map.size(),CV_32SC1,cv::Scalar(0));
        for (const auto &node:evidence) {
            if (!grid.addedNodes().count(node.id)) continue;
            cv::Mat votes(map.size(),CV_8UC1,cv::Scalar(0));
            auto mark=[&](const cv::Mat &cells,unsigned char bit) {
                for (int i=0;i<cells.cols;++i) {
                    const float *p=cells.ptr<float>(0,i);
                    const float z=cells.channels()==2 || cells.channels()==5?0.f:p[2];
                    const auto world=rtabmap::util3d::transformPoint(cv::Point3f(p[0],p[1],z),node.pose);
                    const int x=(world.x-xMin)/grid.getCellSize(), y=(world.y-yMin)/grid.getCellSize();
                    if (x>=0 && x<map.cols && y>=0 && y<map.rows) votes.at<unsigned char>(y,x)|=bit;
                }
            };
            mark(node.ground,1);mark(node.empty,1);mark(node.obstacles,2);
            for (int r=0;r<map.rows;++r) for (int c=0;c<map.cols;++c) {
                const auto vote=votes.at<unsigned char>(r,c);
                if (vote&2) ++hitFrames.at<int>(r,c);
                else if (vote&1) ++freeFrames.at<int>(r,c);
            }
        }
        std::ofstream confidence(std::string(argv[2])+".confidence.bin",std::ios::binary);
        confidence.write("RCONF01\0",8);
        write<int32_t>(confidence,map.rows);write<int32_t>(confidence,map.cols);
        write<float>(confidence,xMin);write<float>(confidence,yMin);write<float>(confidence,grid.getCellSize());
        for (const auto &matrix:{probability,hitFrames,freeFrames})
            for (int r=0;r<matrix.rows;++r)
                confidence.write(reinterpret_cast<const char *>(matrix.ptr(r)),matrix.cols*matrix.elemSize());
        if (!confidence) throw std::runtime_error("Failed to save confidence evidence");
        std::ofstream meta(std::string(argv[2]) + ".json");
        meta << std::setprecision(9) << "{\"native_version\":\"" << RTABMAP_VERSION
             << "\",\"nodes\":" << poses.size() << ",\"rows\":" << map.rows
             << ",\"cols\":" << map.cols << ",\"x_min\":" << xMin
             << ",\"y_min\":" << yMin << ",\"resolution\":" << grid.getCellSize()
             << ",\"assembly\":\"" << argv[3] << "\"}\n";
        std::cout << "Assembled " << poses.size() << " local grids with RTAB-Map "
                  << RTABMAP_VERSION << ": " << map.cols << "x" << map.rows << std::endl;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
