// Load a binary_compressed PCD (any fields, via PCLPointCloud2 so nothing is
// dropped) and re-save as plain uncompressed binary PCD.
#include <pcl/io/pcd_io.h>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: " << argv[0] << " <in.pcd> <out.pcd>\n";
    return 1;
  }
  pcl::PCLPointCloud2 cloud;
  if (pcl::io::loadPCDFile(argv[1], cloud) < 0) {
    std::cerr << "failed to load " << argv[1] << "\n";
    return 1;
  }
  std::cerr << "loaded " << cloud.width * cloud.height << " points, "
            << cloud.fields.size() << " fields\n";
  pcl::PCDWriter writer;
  if (writer.writeBinary(argv[2], cloud) < 0) {
    std::cerr << "failed to write " << argv[2] << "\n";
    return 1;
  }
  std::cerr << "wrote uncompressed binary PCD to " << argv[2] << "\n";
  return 0;
}
