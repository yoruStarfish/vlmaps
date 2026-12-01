// General RGB-D geometry input: calibrated depth files and poses, no database,
// reference map, semantic category, frame-specific mask, or region coordinates.
#include <rtabmap/core/LocalGridMaker.h>
#include <rtabmap/utilite/ULogger.h>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>

template<class T> T read(std::istream &s) {
    T v; if (!s.read(reinterpret_cast<char *>(&v), sizeof(v))) throw std::runtime_error("Truncated input");
    return v;
}
std::string readString(std::istream &s) {
    uint32_t n = read<uint32_t>(s);
    if (n > 1000000) throw std::runtime_error("Invalid string");
    std::string v(n, '\0');
    if (n && !s.read(&v[0], n)) throw std::runtime_error("Truncated string");
    return v;
}
template<class T> void write(std::ostream &s, T v) {s.write(reinterpret_cast<const char *>(&v), sizeof(v));}
void writeString(std::ostream &s, const std::string &v) {write<uint32_t>(s, v.size()); s.write(v.data(), v.size());}
cv::Mat readPose(std::istream &s) {
    cv::Mat p(3, 4, CV_32F);
    if (!s.read(reinterpret_cast<char *>(p.data), 48)) throw std::runtime_error("Truncated transform");
    return p;
}
void writeMat(std::ostream &s, const cv::Mat &m) {
    write<int32_t>(s, m.empty()?0:m.rows); write<int32_t>(s, m.empty()?0:m.cols);
    write<int32_t>(s, m.empty()?CV_32F:m.type());
    const uint64_t bytes = m.total()*m.elemSize(); write<uint64_t>(s, bytes);
    if (bytes) s.write(reinterpret_cast<const char *>(m.data), bytes);
}
int main(int argc, char **argv) {
    try {
        if (argc != 3) throw std::runtime_error("usage: depth_grids manifest.bin local_grids.bin");
        ULogger::setLevel(ULogger::kWarning);
        std::ifstream in(argv[1], std::ios::binary);
        char magic[8];
        if (!in.read(magic, 8) || std::string(magic, 8) != std::string("RDEPTH1\0", 8))
            throw std::runtime_error("Invalid manifest");
        auto count = read<uint32_t>(in);
        if (count > 10000) throw std::runtime_error("Too many parameters");
        rtabmap::ParametersMap params;
        for (uint32_t i=0; i<count; ++i) {auto k=readString(in); auto v=readString(in); params[k]=v;}
        double k[9]; if (!in.read(reinterpret_cast<char *>(k), sizeof(k))) throw std::runtime_error("Invalid K");
        auto camera = readPose(in);
        const int width=read<int32_t>(in), height=read<int32_t>(in);
        count=read<uint32_t>(in);
        if (!count || count > 1000000 || width <= 0 || height <= 0) throw std::runtime_error("Invalid frame count/shape");
        rtabmap::CameraModel model(k[0], k[4], k[2], k[5], rtabmap::Transform(camera), 0., cv::Size(width,height));
        rtabmap::LocalGridMaker maker(params);
        std::ofstream out(argv[2], std::ios::binary);
        out.write("RGRID01\0",8); write<uint32_t>(out, params.size());
        for (auto &p: params) {writeString(out,p.first); writeString(out,p.second);}
        write<uint32_t>(out,count);
        for (uint32_t i=0; i<count; ++i) {
            const int id=read<int32_t>(in); auto pose=readPose(in); auto path=readString(in);
            cv::Mat depth=cv::imread(path, cv::IMREAD_UNCHANGED);
            if (depth.size()!=cv::Size(width,height) || (depth.type()!=CV_16UC1 && depth.type()!=CV_32FC1))
                throw std::runtime_error("Invalid calibrated depth image: "+path);
            cv::Mat color(height,width,CV_8UC3,cv::Scalar(0,0,0));
            rtabmap::SensorData data(color,depth,model,id);
            rtabmap::Signature node(data); node.setPose(rtabmap::Transform(pose));
            cv::Mat ground,obstacle,empty; cv::Point3f view;
            maker.createLocalMap(node,ground,obstacle,empty,view);
            write<int32_t>(out,id); out.write(reinterpret_cast<const char *>(pose.data),48);
            write<float>(out,maker.getCellSize()); write<float>(out,view.x);write<float>(out,view.y);write<float>(out,view.z);
            writeMat(out,ground);writeMat(out,obstacle);writeMat(out,empty);
            if (i%100==0 || i+1==count) std::cout << "Depth grids " << i+1 << '/' << count << std::endl;
        }
        if (!out) throw std::runtime_error("Failed to save depth grids");
        return 0;
    } catch (const std::exception &e) {std::cerr << e.what() << std::endl; return 1;}
}
