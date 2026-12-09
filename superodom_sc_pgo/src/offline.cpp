// Copyright 2026 UT AMRL contributors. SPDX-License-Identifier: BSD-3-Clause
// Scan Context + verified submap ICP + robust SE(3) pose graph, offline.
#include "scancontext/Scancontext.h"
#include <Eigen/Geometry>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <yaml-cpp/yaml.h>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
using Cloud = pcl::PointCloud<pcl::PointXYZI>;
using Mat = Eigen::Matrix4d;
struct Pose { double time; Mat T; };
struct Scan { double time; std::string file; };
struct Keyframe { size_t pose; Cloud::Ptr cloud; double distance; };
struct Candidate { int id; double score; int shift; };
struct Fit {
  bool accepted = false;
  Mat T = Mat::Identity();
  double rmse = 1e6, overlap = 0, reverse = 0;
  size_t non_ground = 0;
  std::string reason = "icp_not_converged";
};

std::vector<std::string> split(const std::string& line) {
  std::stringstream s(line); std::string cell; std::vector<std::string> out;
  while (std::getline(s, cell, ',')) out.push_back(cell);
  return out;
}
std::vector<Pose> readPoses(const fs::path& file) {
  std::ifstream in(file); std::string line;
  if (!std::getline(in, line) || line != "timestamp,x,y,z,qw,qx,qy,qz")
    throw std::runtime_error("Expected timestamp,x,y,z,qw,qx,qy,qz: " + file.string());
  std::vector<Pose> out;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    auto c = split(line);
    if (c.size() != 8) throw std::runtime_error("Malformed pose row");
    std::array<double,8> x;
    for (size_t i=0;i<8;++i) {
      x[i] = std::stod(c[i]);
      if (!std::isfinite(x[i])) throw std::runtime_error("Non-finite pose");
    }
    Eigen::Quaterniond q(x[4],x[5],x[6],x[7]);
    if (std::abs(q.norm()-1) > 1e-3 || (!out.empty() && x[0]<=out.back().time))
      throw std::runtime_error("Invalid rotation or non-monotonic poses");
    Mat T = Mat::Identity(); T.block<3,3>(0,0) = q.normalized().toRotationMatrix();
    T.block<3,1>(0,3) = Eigen::Vector3d(x[1],x[2],x[3]); out.push_back({x[0],T});
  }
  if (out.size()<2) throw std::runtime_error("Too few poses");
  return out;
}
std::vector<Scan> readScans(const fs::path& root) {
  std::ifstream in(root / "lidar_timestamps.csv"); std::string line;
  if (!std::getline(in,line)) throw std::runtime_error("Missing lidar index");
  auto header=split(line);
  auto column=[&](const std::string& n) {
    auto p=std::find(header.begin(),header.end(),n);
    if(p==header.end()) throw std::runtime_error("Missing index column: "+n);
    return std::distance(header.begin(),p);
  };
  auto t=column("timestamp"), f=column("file"); std::vector<Scan> out;
  while(std::getline(in,line)) {
    auto c=split(line); if(c.size()<=size_t(std::max(t,f))) continue;
    fs::path p(c[f]);
    if(p.is_absolute() || p.has_parent_path()) throw std::runtime_error("Scan path must be a filename");
    double time=std::stod(c[t]);
    if(!std::isfinite(time) || (!out.empty() && time<=out.back().time))
      throw std::runtime_error("Invalid lidar timestamps");
    out.push_back({time,c[f]});
  }
  if(out.empty()) throw std::runtime_error("Empty lidar index");
  return out;
}
Cloud::Ptr voxel(const Cloud::Ptr& in, double leaf) {
  Cloud::Ptr out(new Cloud); pcl::VoxelGrid<pcl::PointXYZI> f;
  f.setLeafSize(leaf,leaf,leaf); f.setInputCloud(in); f.filter(*out); return out;
}
Cloud::Ptr transformed(const Cloud::Ptr& in,const Mat& T) {
  Cloud::Ptr out(new Cloud); pcl::transformPointCloud(*in,*out,T.cast<float>()); return out;
}
Cloud::Ptr loadCloud(const fs::path& file,const Mat& mount,const YAML::Node& c) {
  std::ifstream in(file,std::ios::binary|std::ios::ate);
  if(!in || in.tellg()%16!=0) throw std::runtime_error("Invalid XYZI file: "+file.string());
  size_t n=size_t(in.tellg())/16; in.seekg(0); Cloud::Ptr cloud(new Cloud); cloud->reserve(n);
  double lo=c["min_range_m"].as<double>(), hi=c["max_range_m"].as<double>();
  for(size_t i=0;i<n;++i) {
    std::array<float,4> v; in.read(reinterpret_cast<char*>(v.data()),16);
    if(!std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);})) continue;
    Eigen::Vector3d p(v[0],v[1],v[2]); if(p.norm()<lo || p.norm()>hi) continue;
    p=mount.block<3,3>(0,0)*p+mount.block<3,1>(0,3);
    pcl::PointXYZI q; q.x=p.x();q.y=p.y();q.z=p.z();q.intensity=v[3];cloud->push_back(q);
  }
  return voxel(cloud,c["scan_voxel_m"].as<double>());
}
double angle(const Mat& T) {return Eigen::AngleAxisd(T.block<3,3>(0,0)).angle();}
Mat interpolate(const Mat& a,const Mat& b,double u) {
  Mat out=Mat::Identity();
  out.block<3,3>(0,0)=Eigen::Quaterniond(a.block<3,3>(0,0)).slerp(u,Eigen::Quaterniond(b.block<3,3>(0,0))).toRotationMatrix();
  out.block<3,1>(0,3)=(1-u)*a.block<3,1>(0,3)+u*b.block<3,1>(0,3);return out;
}
std::vector<Pose> correctHistory(const std::vector<Pose>& poses,
    const std::vector<size_t>& ids,const std::vector<Mat>& optimized) {
  std::vector<Mat> corrections;
  for(size_t k=0;k<ids.size();++k) corrections.push_back(optimized[k]*poses[ids[k]].T.inverse());
  std::vector<Pose> out; size_t j=0;
  for(size_t i=0;i<poses.size();++i) {
    while(j+1<ids.size() && i>=ids[j+1]) ++j;
    Mat correction=corrections[j];
    if(i<ids.front()) correction=corrections.front();
    else if(j+1<ids.size()) {
      double u=(poses[i].time-poses[ids[j]].time)/(poses[ids[j+1]].time-poses[ids[j]].time);
      correction=interpolate(corrections[j],corrections[j+1],u);
    }
    out.push_back({poses[i].time,correction*poses[i].T});
  }
  return out;
}
void writePoses(const fs::path& file,const std::vector<Pose>& poses) {
  std::ofstream out(file);out<<"timestamp,x,y,z,qw,qx,qy,qz\n"<<std::fixed<<std::setprecision(9);
  for(const auto& p:poses) {
    Eigen::Quaterniond q(p.T.block<3,3>(0,0));q.normalize();
    out<<p.time<<','<<p.T(0,3)<<','<<p.T(1,3)<<','<<p.T(2,3)<<','
       <<q.w()<<','<<q.x()<<','<<q.y()<<','<<q.z()<<'\n';
  }
}
Cloud::Ptr submap(int center,int neighbors,const std::vector<Keyframe>& keys,
    const std::vector<Pose>& poses,double leaf) {
  Cloud::Ptr all(new Cloud); const Mat inv=poses[keys[center].pose].T.inverse();
  for(int i=std::max(0,center-neighbors);i<=std::min(int(keys.size())-1,center+neighbors);++i) {
    // Do not create a local submap spanning a long standstill or recorder outage.
    if(std::abs(poses[keys[i].pose].time-poses[keys[center].pose].time)>15) continue;
    *all+=*transformed(keys[i].cloud,inv*poses[keys[i].pose].T);
  }
  return voxel(all,leaf);
}
struct Overlap {double ratio,rmse; size_t non_ground;};
Overlap overlap(const Cloud::Ptr& source,const Cloud::Ptr& target,double threshold) {
  pcl::KdTreeFLANN<pcl::PointXYZI> tree;tree.setInputCloud(target);
  size_t n=0,non_ground=0;double sq=0;std::vector<int> ids(1);std::vector<float> dist(1);
  for(const auto& p:*source) {
    if(tree.nearestKSearch(p,1,ids,dist) && dist[0]<threshold*threshold) {
      ++n;sq+=dist[0];if(p.z>0.3) ++non_ground;
    }
  }
  return {double(n)/std::max(size_t(1),source->size()),n?std::sqrt(sq/n):1e6,non_ground};
}
Fit align(const Cloud::Ptr& source,const Cloud::Ptr& target,const Mat& seed,const YAML::Node& c) {
  Fit fit;Mat T=seed;
  for(auto stage:std::vector<std::pair<double,double>>{{0.8,4.0},{0.5,2.0},{0.35,1.0}}) {
    pcl::IterativeClosestPoint<pcl::PointXYZI,pcl::PointXYZI> icp;
    icp.setInputSource(voxel(source,stage.first));icp.setInputTarget(voxel(target,stage.first));
    icp.setMaxCorrespondenceDistance(stage.second);icp.setMaximumIterations(60);
    icp.setTransformationEpsilon(1e-7);icp.setEuclideanFitnessEpsilon(1e-7);
    Cloud out;icp.align(out,T.cast<float>());
    if(!icp.hasConverged()) return fit;
    T=icp.getFinalTransformation().cast<double>();
    // Reproject accumulated float roundoff onto SO(3) before graph construction.
    Eigen::Quaterniond q(T.block<3,3>(0,0));T.block<3,3>(0,0)=q.normalized().toRotationMatrix();
  }
  if(!T.allFinite()) return fit;
  auto moved=transformed(source,T);
  auto f=overlap(moved,target,c["icp_inlier_distance_m"].as<double>());
  auto b=overlap(target,moved,c["icp_inlier_distance_m"].as<double>());
  fit.T=T;fit.rmse=f.rmse;fit.overlap=f.ratio;fit.reverse=b.ratio;fit.non_ground=f.non_ground;
  if(T.block<3,1>(0,3).norm()>c["icp_max_translation_m"].as<double>()) fit.reason="translation";
  else if(f.rmse>c["icp_max_rmse_m"].as<double>()) fit.reason="rmse";
  else if(f.ratio<c["icp_min_overlap"].as<double>() || b.ratio<c["icp_min_reverse_overlap"].as<double>()) fit.reason="overlap";
  else if(f.non_ground<c["icp_min_non_ground_inliers"].as<size_t>()) fit.reason="non_ground_support";
  else {fit.accepted=true;fit.reason="accepted";}
  return fit;
}
gtsam::Pose3 pose3(const Mat& T) {return gtsam::Pose3(T);}
gtsam::SharedNoiseModel noise(double r,double t) {
  gtsam::Vector6 sig;sig<<r,r,r,t,t,t;return gtsam::noiseModel::Diagonal::Sigmas(sig);
}
gtsam::Values optimize(const gtsam::NonlinearFactorGraph& graph,const gtsam::Values& init) {
  gtsam::LevenbergMarquardtParams p;p.setMaxIterations(100);p.setRelativeErrorTol(1e-7);
  return gtsam::LevenbergMarquardtOptimizer(graph,init,p).optimize();
}
void require(bool ok,const char* message) {if(!ok) throw std::runtime_error(message);}
void selfTest() {
  // An asymmetric scene must recover yaw rather than merely matching a circle.
  SCManager manager; Cloud old;
  std::mt19937 descriptorRng(13);std::uniform_real_distribution<float> unit(0,1);
  for(int i=0;i<1400;++i) {
    pcl::PointXYZI p;p.x=2+25*unit(descriptorRng);p.y=-20+35*unit(descriptorRng);
    p.z=-1+3*unit(descriptorRng)+.1*p.x;old.push_back(p);
  }
  Mat turn=Mat::Identity();turn.block<3,3>(0,0)=Eigen::AngleAxisd(M_PI/2,Eigen::Vector3d::UnitZ()).toRotationMatrix();
  auto current=transformed(Cloud::Ptr(new Cloud(old)),turn.inverse());
  auto a=manager.makeScancontext(*current),b=manager.makeScancontext(old);
  auto result=manager.distanceBtnScanContext(a,b);
  double yaw=-result.second*2*M_PI/60;
  std::cout<<"Scan Context test distance="<<result.first<<" shift="<<result.second<<" yaw="<<yaw<<std::endl;
  require(std::abs(std::remainder(yaw-M_PI/2,2*M_PI))<0.11,"Scan Context yaw sign");
  std::vector<Pose> poses;for(int i=0;i<5;++i) {Mat T=Mat::Identity();T(0,3)=i;poses.push_back({double(i),T});}
  Mat end=poses.back().T;end(0,3)=3;
  auto out=correctHistory(poses,{0,4},{poses[0].T,end});
  require(std::abs(out[2].T(0,3)-1.5)<1e-9,"Full-history correction interpolation");
  for(size_t i=0;i<out.size();++i) require(out[i].time==poses[i].time,"Timestamp preservation");
  gtsam::NonlinearFactorGraph graph;gtsam::Values initial;
  for(size_t i=0;i<poses.size();++i) {
    initial.insert(i,pose3(poses[i].T));
    if(i) graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(i-1,i,pose3(poses[i-1].T.inverse()*poses[i].T),noise(.05,.2));
  }
  graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(0,pose3(poses[0].T),noise(1e-6,1e-6));
  Mat closure=Mat::Identity();closure(0,3)=3;
  graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(0,4,pose3(closure),noise(.01,.01));
  auto optimized=optimize(graph,initial);
  require(std::abs(optimized.at<gtsam::Pose3>(4).x()-3)<.01,"Loop factor must correct history");
  auto noLoop=correctHistory(poses,{0,4},{poses.front().T,poses.back().T});
  require((noLoop[2].T-poses[2].T).norm()<1e-10,"No-loop identity");
  YAML::Node c=YAML::Load("icp_inlier_distance_m: 0.6\nicp_max_translation_m: 12\nicp_max_rmse_m: 0.28\nicp_min_overlap: 0.5\nicp_min_reverse_overlap: 0.35\nicp_min_non_ground_inliers: 200\n");
  Cloud::Ptr target(new Cloud);std::mt19937 rng(7);std::uniform_real_distribution<float> u(-8,8);
  for(int i=0;i<4000;++i) {pcl::PointXYZI p;p.x=u(rng);p.y=u(rng);p.z=u(rng)*.3+1;target->push_back(p);}
  Mat truth=Mat::Identity();truth.block<3,3>(0,0)=Eigen::AngleAxisd(.3,Eigen::Vector3d::UnitZ()).toRotationMatrix();
  truth.block<3,1>(0,3)=Eigen::Vector3d(.8,-.3,.1);
  auto source=transformed(target,truth.inverse());Mat seed=truth;seed.block<3,1>(0,3).setZero();
  auto fit=align(source,target,seed,c);
  require(fit.accepted && (fit.T-truth).norm()<.05,"Verified ICP relative transform");
  c["icp_min_non_ground_inliers"]=1000000;
  require(!align(source,target,truth,c).accepted,"Reject unsupported loop");
  std::cout<<"geometry_and_graph: PASS"<<std::endl;
}

int main(int argc,char** argv) try {
  if(argc==2 && std::string(argv[1])=="--self-test") {selfTest();return 0;}
  if(argc!=2) {std::cerr<<"Usage: sc_pgo_offline request.yaml | --self-test\n";return 2;}
  YAML::Node request=YAML::LoadFile(argv[1]);
  YAML::Node c=YAML::LoadFile(request["config"].as<std::string>());
  if(request["overrides"]) for(const auto& p:request["overrides"]) c[p.first.as<std::string>()]=p.second;
  fs::path output=request["output"].as<std::string>(),store=request["lidar"].as<std::string>();
  fs::create_directories(output);
  auto poses=readPoses(request["odometry"].as<std::string>());auto scans=readScans(store);
  Mat mount;
  for(int i=0;i<16;++i) mount(i/4,i%4)=request["T_body_lidar"][i].as<double>();
  require(mount.allFinite() && (mount.row(3)-Eigen::RowVector4d(0,0,0,1)).norm()<1e-8 &&
    (mount.block<3,3>(0,0).transpose()*mount.block<3,3>(0,0)-Eigen::Matrix3d::Identity()).norm()<1e-5 &&
    mount.block<3,3>(0,0).determinant()>0,"Invalid T_body_lidar");
  SCManager sc;sc.setMaximumRadius(c["max_range_m"].as<double>());
  std::vector<Keyframe> keys;std::vector<double> distance(poses.size(),0);
  size_t cursor=0;int unmatched=0;
  for(size_t i=0;i<poses.size();++i) {
    if(i) distance[i]=distance[i-1]+(poses[i].T.block<3,1>(0,3)-poses[i-1].T.block<3,1>(0,3)).norm();
    if(!keys.empty() && i+1<poses.size()) {
      auto prev=keys.back().pose;
      if(distance[i]-distance[prev]<c["keyframe_distance_m"].as<double>() &&
         angle(poses[prev].T.inverse()*poses[i].T)<c["keyframe_angle_deg"].as<double>()*M_PI/180 &&
         poses[i].time-poses[prev].time<c["keyframe_time_s"].as<double>()) continue;
    }
    while(cursor+1<scans.size() && std::abs(scans[cursor+1].time-poses[i].time)<std::abs(scans[cursor].time-poses[i].time)) ++cursor;
    if(std::abs(scans[cursor].time-poses[i].time)>c["timestamp_tolerance_s"].as<double>()) {++unmatched;continue;}
    auto cloud=loadCloud(store/scans[cursor].file,mount,c);
    if(cloud->size()<300) {++unmatched;continue;}
    keys.push_back({i,cloud,distance[i]});sc.makeAndSaveScancontextAndKeys(*cloud);
    if(keys.size()%100==0) std::cout<<"keyframes "<<keys.size()<<std::endl;
  }
  require(keys.size()>2,"Too few keyframes with matching scans");
  gtsam::NonlinearFactorGraph graph;gtsam::Values initial;
  for(size_t i=0;i<keys.size();++i) {
    initial.insert(i,pose3(poses[keys[i].pose].T));
    if(!i) graph.emplace_shared<gtsam::PriorFactor<gtsam::Pose3>>(0,pose3(poses[keys[i].pose].T),noise(1e-6,1e-6));
    else {
      Mat delta=poses[keys[i-1].pose].T.inverse()*poses[keys[i].pose].T;
      double scale=std::sqrt(std::max(1.,keys[i].distance-keys[i-1].distance));
      graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(i-1,i,pose3(delta),
        noise(c["odom_rotation_sigma_rad"].as<double>()*scale,c["odom_translation_sigma_m"].as<double>()*scale));
    }
  }
  auto loopNoise=gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Huber::Create(c["robust_huber_k"].as<double>()),
    noise(c["loop_rotation_sigma_rad"].as<double>(),c["loop_translation_sigma_m"].as<double>()));
  std::ofstream events(output/"candidates.csv");events<<std::setprecision(12);
  events<<"query_keyframe,history_keyframe,query_timestamp,history_timestamp,sc_distance,rmse_m,overlap,reverse_overlap,non_ground_inliers,accepted,reason,relative_translation_m\n";
  std::vector<std::pair<int,int>> loops;std::vector<Mat> measurements;double lastLoop=-1e9;int tested=0;
  for(int i=0;i<int(keys.size());++i) {
    if(keys[i].distance-lastLoop<c["loop_spacing_m"].as<double>()) continue;
    std::vector<std::pair<double,int>> ring;
    for(int j=0;j<i;++j) {
      if(poses[keys[i].pose].time-poses[keys[j].pose].time<c["loop_time_gap_s"].as<double>() ||
         keys[i].distance-keys[j].distance<c["loop_path_gap_m"].as<double>()) continue;
      ring.emplace_back((sc.polarcontext_invkeys_[i]-sc.polarcontext_invkeys_[j]).squaredNorm(),j);
    }
    std::sort(ring.begin(),ring.end());std::vector<Candidate> candidates;
    for(size_t n=0;n<std::min(ring.size(),c["ring_candidates"].as<size_t>());++n) {
      int j=ring[n].second;
      auto d=sc.distanceBtnScanContext(sc.polarcontexts_[i],sc.polarcontexts_[j]);
      if(d.first<c["sc_distance_threshold"].as<double>()) candidates.push_back({j,d.first,d.second});
    }
    std::sort(candidates.begin(),candidates.end(),[](const Candidate& a,const Candidate& b){return a.score<b.score;});
    std::vector<int> tried;
    for(const auto& candidate:candidates) {
      int j=candidate.id;
      if(std::any_of(tried.begin(),tried.end(),[&](int k){return std::abs(keys[k].distance-keys[j].distance)<8;})) continue;
      tried.push_back(j);if(tried.size()>c["max_candidates"].as<size_t>()) break;
      int neighbors=c["submap_neighbors"].as<int>();
      auto source=submap(i,1,keys,poses,c["scan_voxel_m"].as<double>());
      auto target=submap(j,neighbors,keys,poses,c["scan_voxel_m"].as<double>());
      Mat seed=Mat::Identity();double yaw=-candidate.shift*2*M_PI/60;
      seed.block<3,3>(0,0)=Eigen::AngleAxisd(yaw,Eigen::Vector3d::UnitZ()).toRotationMatrix();
      Fit fit=align(source,target,seed,c);++tested;
      events<<i<<','<<j<<','<<poses[keys[i].pose].time<<','<<poses[keys[j].pose].time<<','
        <<candidate.score<<','<<fit.rmse<<','<<fit.overlap<<','<<fit.reverse<<','<<fit.non_ground<<','
        <<fit.accepted<<','<<fit.reason<<','<<fit.T.block<3,1>(0,3).norm()<<'\n';events.flush();
      if(fit.accepted) {
        graph.emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(j,i,pose3(fit.T),loopNoise);
        loops.emplace_back(j,i);measurements.push_back(fit.T);lastLoop=keys[i].distance;
        std::cout<<"loop "<<j<<" -> "<<i<<" SC="<<candidate.score<<" rmse="<<fit.rmse<<" overlap="<<fit.overlap<<std::endl;
        break;
      }
    }
    if(i%100==0) std::cout<<"search "<<i<<'/'<<keys.size()<<" verified="<<loops.size()<<" tested="<<tested<<std::endl;
  }
  std::cout<<"Optimizing "<<keys.size()<<" poses and "<<loops.size()<<" loops"<<std::endl;
  double before=graph.error(initial);auto result=optimize(graph,initial);double after=graph.error(result);
  require(std::isfinite(after) && after<=before+1e-5,"Graph optimization failed");
  std::vector<size_t> ids;std::vector<Mat> optimized;std::vector<Pose> kposes;
  for(size_t i=0;i<keys.size();++i) {
    ids.push_back(keys[i].pose);optimized.push_back(result.at<gtsam::Pose3>(i).matrix());
    kposes.push_back({poses[keys[i].pose].time,optimized.back()});
  }
  auto corrected=correctHistory(poses,ids,optimized);
  writePoses(output/"odometry.csv",corrected);writePoses(output/"keyframes.csv",kposes);
  std::ofstream residuals(output/"loops.csv");
  residuals<<"history_keyframe,query_keyframe,history_timestamp,query_timestamp,translation_residual_m,rotation_residual_rad\n"<<std::setprecision(12);
  double maxResidual=0;
  for(size_t n=0;n<loops.size();++n) {
    auto [j,i]=loops[n];Mat error=measurements[n].inverse()*optimized[j].inverse()*optimized[i];
    double t=error.block<3,1>(0,3).norm();maxResidual=std::max(t,maxResidual);
    residuals<<j<<','<<i<<','<<poses[keys[j].pose].time<<','<<poses[keys[i].pose].time<<','<<t<<','<<angle(error)<<'\n';
  }
  auto endpoint=[](const std::vector<Pose>& p){return (p.back().T.block<3,1>(0,3)-p.front().T.block<3,1>(0,3)).norm();};
  std::ofstream summary(output/"report.json");summary<<std::setprecision(12)
    <<"{\n  \"method\": \"superodom_sc_pgo_offline\",\n  \"poses\": "<<poses.size()
    <<",\n  \"keyframes\": "<<keys.size()<<",\n  \"unmatched_keyframes\": "<<unmatched
    <<",\n  \"tested_candidates\": "<<tested<<",\n  \"accepted_loops\": "<<loops.size()
    <<",\n  \"graph_error_before\": "<<before<<",\n  \"graph_error_after\": "<<after
    <<",\n  \"max_loop_translation_residual_m\": "<<maxResidual
    <<",\n  \"endpoint_separation_before_m\": "<<endpoint(poses)
    <<",\n  \"endpoint_separation_after_m\": "<<endpoint(corrected)
    <<",\n  \"ground_truth_validated\": false,\n  \"deskewed_scans\": false\n}\n";
  std::ofstream effective(output/"effective_config.yaml");effective<<c<<'\n';
  return 0;
} catch(const std::exception& e) {std::cerr<<"SC-PGO failed: "<<e.what()<<std::endl;return 1;}
