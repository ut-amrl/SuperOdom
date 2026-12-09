# Source provenance

`include/scancontext/*` and `include/aloam_velodyne/tic_toc.h` are vendored from
https://github.com/taehun-kmu/SC_PGO at
`a95c8456bf971f9cefc9f566ec49099c6a294465` (BSD-3-Clause; see LICENSE.sc_pgo).
Scan Context originates in the work of Giseop Kim and Ayoung Kim and the
SC-A-LOAM / FAST_LIO_SLAM projects. Nanoflann and its adaptor retain their
embedded copyright and BSD license notices. Unused ROS/OpenCV includes are
removed from Scancontext.h for offline use. The descriptor implementation is
otherwise unchanged. Its original frame-count detector is not called: the
offline driver filters candidates by elapsed time and traveled distance.

The offline driver is a new integration, using the Scan Context + ICP + robust
GTSAM pose-graph architecture of SC-PGO. Its matching thresholds, data adapter,
full-history export and validation are maintained here in SuperOdom.
