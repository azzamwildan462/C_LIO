// Apply a 3x3 rotation matrix (about the origin) to the x/y/z fields of a
// PCD file, loaded generically via PCLPointCloud2 so every other field
// (intensity, t, time, timestamp, ...) is preserved byte-for-byte.
#include <pcl/io/pcd_io.h>
#include <iostream>
#include <fstream>
#include <cstring>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: " << argv[0] << " <in.pcd> <out.pcd> <rotation_matrix.txt (3x3, row-major)>\n";
    return 1;
  }
  std::ifstream rf(argv[3]);
  if (!rf.is_open()) { std::cerr << "failed to open rotation matrix file\n"; return 1; }
  double R[9];
  for (int i = 0; i < 9; ++i) {
    if (!(rf >> R[i])) { std::cerr << "rotation matrix file must have 9 values\n"; return 1; }
  }
  std::cerr << "Rotation matrix:\n";
  for (int i = 0; i < 3; ++i)
    std::cerr << "  " << R[i*3] << " " << R[i*3+1] << " " << R[i*3+2] << "\n";

  pcl::PCLPointCloud2 cloud;
  if (pcl::io::loadPCDFile(argv[1], cloud) < 0) {
    std::cerr << "failed to load " << argv[1] << "\n";
    return 1;
  }
  std::cerr << "loaded " << cloud.width * cloud.height << " points, "
            << cloud.fields.size() << " fields\n";

  int x_off = -1, y_off = -1, z_off = -1;
  for (const auto& f : cloud.fields) {
    if (f.name == "x") x_off = f.offset;
    if (f.name == "y") y_off = f.offset;
    if (f.name == "z") z_off = f.offset;
  }
  if (x_off < 0 || y_off < 0 || z_off < 0) {
    std::cerr << "x/y/z fields not found\n";
    return 1;
  }

  const size_t n_points = cloud.width * static_cast<size_t>(cloud.height);
  const size_t step = cloud.point_step;
  for (size_t i = 0; i < n_points; ++i) {
    uint8_t* base = cloud.data.data() + i * step;
    float x, y, z;
    std::memcpy(&x, base + x_off, sizeof(float));
    std::memcpy(&y, base + y_off, sizeof(float));
    std::memcpy(&z, base + z_off, sizeof(float));

    double nx = R[0]*x + R[1]*y + R[2]*z;
    double ny = R[3]*x + R[4]*y + R[5]*z;
    double nz = R[6]*x + R[7]*y + R[8]*z;

    float nxf = static_cast<float>(nx), nyf = static_cast<float>(ny), nzf = static_cast<float>(nz);
    std::memcpy(base + x_off, &nxf, sizeof(float));
    std::memcpy(base + y_off, &nyf, sizeof(float));
    std::memcpy(base + z_off, &nzf, sizeof(float));
  }

  pcl::PCDWriter writer;
  if (writer.writeBinaryCompressed(argv[2], cloud) < 0) {
    std::cerr << "failed to write " << argv[2] << "\n";
    return 1;
  }
  std::cerr << "wrote rotated PCD to " << argv[2] << "\n";
  return 0;
}
