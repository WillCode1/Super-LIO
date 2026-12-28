
#include "lio/super_lio_reloc.h"

#include <chrono>
#include <cmath>

using namespace BASIC;
extern Backend backend;

namespace LI2Sup{

SuperLIOReLoc::~SuperLIOReLoc() {
  // The backend has static lifetime. Release its device buffers before CUDA
  // runtime teardown, but never while a search still uses the global map.
  if (reloc_future_.valid()) reloc_future_.wait();
  backend.relocalization->bbs3d.bbs3d_ptr.reset();
}

void SuperLIOReLoc::init(){
  ivox_.reset(new OctVoxMapType(OctVoxMapType::Options{g_ivox_resolution, g_ivox_capacity}));
  kf_.reset(new ESKF());
  data_wrapper_->setESKF(kf_);

  data_wrapper_->load_backend_param(backend, true);
  auto &node = *data_wrapper_;
  lost_check_enabled_ = node.declare_parameter("lio.localization.lost_check_enable", lost_check_enabled_);
  max_velocity_xy_ = node.declare_parameter("lio.localization.max_velocity_xy", max_velocity_xy_);
  max_velocity_z_ = node.declare_parameter("lio.localization.max_velocity_z", max_velocity_z_);
  velocity_fail_frames_ = node.declare_parameter<int>("lio.localization.velocity_fail_frames", velocity_fail_frames_);
  min_match_ratio_ = node.declare_parameter("lio.localization.min_match_ratio", min_match_ratio_);
  match_fail_frames_ = node.declare_parameter<int>("lio.localization.match_fail_frames", match_fail_frames_);
  if (!std::isfinite(max_velocity_xy_) || max_velocity_xy_ <= 0 ||
      !std::isfinite(max_velocity_z_) || max_velocity_z_ <= 0 ||
      !(min_match_ratio_ >= 0 && min_match_ratio_ <= 1) ||
      velocity_fail_frames_ < 1 || match_fail_frames_ < 1)
    throw std::invalid_argument("lio.localization: expected positive speeds/frame counts and match ratio in [0,1]");

  scan_undistort_full_.reset(new PointCloudType());
  ds_undistort_.reset(new PointCloudType());
  world_pc_.reset(new PointCloudType());
  ds_world_.reset(new PointCloudType());
  init_obs_data_.reset(new PointCloudType());
  
  points_world_v3_.reserve(21000);
  abcd_vec_.resize(20000);
  effect_knn_idxs_.resize(20000);
  voxel_grid_fliter_.setLeafSize(g_voxel_fliter_size);

  LOG(INFO) << GREEN << " ---> [SuperLIO]: initialized." << RESET;

  if (!backend.init_localization_mode())
    throw std::runtime_error("Cannot initialize localization prior map");

  // Both initialization and tracking must use the same map, even after a reset.
  const auto &prior = backend.global_map;
  VV3 map_v3;
  map_v3.reserve(prior->size());
  for (const auto &p : *prior)
    if (p.getVector3fMap().allFinite()) map_v3.emplace_back(p.x, p.y, p.z);
  ivox_->insert(map_v3, true);
  data_wrapper_->set_global_map(prior);
  if (g_save_map) point_map_.reset(new PointCloudType());
  data_wrapper_->set_initial_data();
  data_wrapper_->set_gnss_data();
  state_fn_ = &SuperLIOReLoc::stateWaitKFInit;
  LOG(INFO) << "Localization map ready: " << prior->size();
}

bool SuperLIOReLoc::map_init() {
  // The prior has already been inserted once by init().
  return backend.relocalization_ready;
}

void SuperLIOReLoc::resetWindow() {
  imu_count_ = frame_count_ = 0;
  mean_gyro_.setZero();
  mean_acce_.setZero();
  init_obs_data_->clear();
}

void SuperLIOReLoc::resetTracking() {
  // Replacing the filter clears both prediction clocks, covariance, biases,
  // velocities and previous IMU samples. Leave the prior map and matchers intact.
  kf_ = std::make_shared<ESKF>();
  data_wrapper_->setESKF(kf_);
  data_wrapper_->clear();
  backend.relocalization->clear_gnss_pose();
  measures_ = MeasureGroup{};
  propagate_states_.clear();
  scan_undistort_full_->clear();
  ds_undistort_->clear();
  points_body_v3_.clear();
  points_world_v3_.clear();
  effect_knn_num_ = frame_num_ = 0;
  xy_failures_ = z_failures_ = match_failures_ = 0;
  update_delay_ = 100;
  resetWindow();
  state_fn_ = &SuperLIOReLoc::stateWaitKFInit;
}

bool SuperLIOReLoc::AcceptObservation() {
  // An empty normal equation is a missing match, not a numerical fault.
  // With nonzero contributors UpdateObserve fails only on an invalid system/update.
  if (!kf_->Finite() || (!observation_ok_ && matched_points_ > 0)) {
    LOG(ERROR) << "Localization lost: invalid filter state or update; restarting relocalization";
    resetTracking();
    return false;
  }

  const auto state = kf_->GetSysState();
  const auto total = ds_undistort_->size();
  const double ratio = total ? static_cast<double>(matched_points_) / total : 0.;
  const double xy = std::hypot(state.v.x(), state.v.y());
  const double z = std::abs(state.v.z());
  auto count = [](int &n, bool bad, int limit) {
    if (!bad) n = 0;
    else if (n < limit) ++n;
  };
  count(xy_failures_, xy > max_velocity_xy_, velocity_fail_frames_);
  count(z_failures_, z > max_velocity_z_, velocity_fail_frames_);
  count(match_failures_, ratio < min_match_ratio_, match_fail_frames_);

  const char *reason = nullptr;
  if (xy_failures_ >= velocity_fail_frames_) reason = "velocity_xy";
  else if (z_failures_ >= velocity_fail_frames_) reason = "velocity_z";
  else if (match_failures_ >= match_fail_frames_) reason = "low_match_ratio";

  if (reason || xy_failures_ || z_failures_ || match_failures_ ||
      frame_num_ % 10 == 0 || rcutils_logging_logger_is_enabled_for(
          data_wrapper_->get_logger().get_name(), RCUTILS_LOG_SEVERITY_DEBUG)) {
    LOG(INFO) << "LIO health: xy=" << xy << " vz=" << state.v.z()
              << " match=" << ratio << " points=" << matched_points_ << "/" << total
              << " bg=" << state.bg.norm() << " ba=" << state.ba.norm()
              << " streaks=" << xy_failures_ << "," << z_failures_ << "," << match_failures_;
  }
  if (reason && lost_check_enabled_) {
    LOG(ERROR) << "Localization lost: " << reason << " xy=" << xy << "/" << max_velocity_xy_
               << " abs_z=" << z << "/" << max_velocity_z_ << " match=" << ratio << "/" << min_match_ratio_
               << "; restarting relocalization";
    resetTracking();
    return false;
  }
  return true;
}

bool SuperLIOReLoc::process() {
  if (reloc_inflight_) {
    (this->*state_fn_)();
    return false;
  }
  const bool tracking = state_fn_ != &SuperLIOReLoc::stateWaitKFInit;
  if (backend.relocalization->apply_pending_manual_pose(tracking)) {
    if (tracking) resetTracking();
    else resetWindow();
  }
  return SuperLIO::process();
}

bool SuperLIOReLoc::kf_init() {
  auto &reloc = *backend.relocalization;
  if (reloc_inflight_) {
    if (reloc_future_.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
      return false;
    const RelocTaskResult result = reloc_future_.get();
    reloc_inflight_ = false;
    data_wrapper_->clear();  // discard samples received during the search
    if (reloc.apply_pending_manual_pose(true)) {
      LOG(WARNING) << "New manual pose: discarding the background result";
      resetWindow();
      return false;
    }
    if (!result.ok || !result.imu_pose.allFinite()) {
      LOG(WARNING) << "Relocalization failed, waiting for a fresh window";
      resetWindow();
      return false;
    }

    ESKF::Options options;
    options.localization = true;
    options.gyro_var_ = g_imu_ng;
    options.acce_var_ = g_imu_na;
    options.bias_gyro_var_ = g_imu_nbg;
    options.bias_acce_var_ = g_imu_nba;
    options.num_iterations_ = g_kf_max_iterations;
    options.quit_eps_ = g_kf_quit_eps;
    kf_->SetInitialConditions(options, mean_gyro_, V3::Zero(), g_gravity_norm / mean_acce_.norm(),
                              V3(0, 0, -g_gravity_norm));
    auto state = kf_->GetSysState();
    state.R = SO3(result.imu_pose.block<3, 3>(0, 0).cast<scalar>());
    state.p = result.imu_pose.block<3, 1>(0, 3).cast<scalar>();
    state.v.setZero();
    state.timestamp = -1.;
    kf_->SetX(state);
    sys_init_pose_ = last_pose_ = kf_->GetSE3();
    resetWindow();
    LOG(INFO) << "Relocalization success, imu_pose:\n" << result.imu_pose;
    return true;
  }

  const double lidar_time = measures_.lidar.end_time;
  if (reloc.algorithm_type == "manually_set" && !reloc.has_manual_pose() &&
      !reloc.has_recent_gnss(lidar_time)) {
    if (frame_count_) resetWindow();
    return false;
  }
  if (!measures_.lidar.pc || measures_.lidar.pc->empty() || measures_.imu.empty()) return false;
  for (const auto &imu : measures_.imu) {
    if (!imu.acc.allFinite() || !imu.gyr.allFinite()) continue;
    ++imu_count_;
    mean_gyro_ += (imu.gyr - mean_gyro_) / imu_count_;
    mean_acce_ += (imu.acc - mean_acce_) / imu_count_;
  }
  for (const auto &p : *measures_.lidar.pc)
    init_obs_data_->emplace_back(p.x, p.y, p.z, p.intensity);
  if (++frame_count_ < reloc.accumulate_frames) return false;
  if (!imu_count_ || !(mean_acce_.norm() > 1e-6) || !mean_acce_.allFinite() || !mean_gyro_.allFinite()) {
    resetWindow();
    return false;
  }

  const M3 aligned = Quat::FromTwoVectors(mean_acce_.normalized(), V3::UnitZ()).toRotationMatrix();
  const scalar yaw = std::atan2(aligned(1, 0), aligned(0, 0));
  const M3 rot = Eigen::AngleAxis<scalar>(-yaw, V3::UnitZ()) * aligned;
  reloc.update_imu_tilt(EigenMath::RotationMatrix2RPY(M3D(rot.cast<double>())));
  if (reloc.algorithm_type == "bbs3d") {
    const M3D lidar_rot = (rot * g_lidar_imu.R_.matrix()).cast<double>();
    const V3D rpy = EigenMath::RotationMatrix2RPY(lidar_rot);
    reloc.bbs3d.reset_rpy(V3D(rpy.x(), rpy.y(), 0.));
  }

  // The worker owns this cloud. No callbacks touch its pose seed or IMU means.
  CloudPtr scan(new PointCloudType());
  scan.swap(init_obs_data_);
  LOG(INFO) << "RELOC start frames=" << frame_count_ << " points=" << scan->size();
  try {
    reloc_future_ = std::async(std::launch::async, [scan, lidar_time]() {
      RelocTaskResult r;
      try {
        r.ok = backend.run_relocalization(scan, lidar_time, r.imu_pose);
      } catch (const std::exception &e) {
        LOG(ERROR) << "Relocalization worker: " << e.what();
      }
      return r;
    });
    reloc_inflight_ = true;
  } catch (const std::exception &e) {
    LOG(ERROR) << "Cannot start relocalization: " << e.what();
    resetWindow();
  }
  return false;
}

void SuperLIOReLoc::UpdateMap() {
  if(!g_update_map) return;
  
  if(update_delay_ > 0){
    update_delay_--;
    std::cout << "Update map Delay: " << 100 - update_delay_ << " %" << std::endl;
    return;
  }

  const size_t ptsize = ds_undistort_->size();
  if (ptsize == 0 || ptsize > std::size(effect_mask_) || !kf_->Finite() || kf_->GetTime() < 0) return;
  
  last_pose_ = kf_->GetSE3();
  points_world_v3_.resize(ptsize);
  
  const auto R = last_pose_.R_;
  const auto t = last_pose_.t_;
  
  for (size_t i = 0; i < ptsize; ++i) {
    const auto& pt = points_body_v3_[i];
    points_world_v3_[i] = R * pt + t;
  }
  
  ivox_->insert(points_world_v3_);

}


void SuperLIOReLoc::Output() {
  if (!kf_->Finite() || kf_->GetTime() < 0) return;
  auto state = kf_->GetNavState();
  data_wrapper_->pub_odom(state);

  Eigen::Matrix4f transformation = Eigen::Matrix4f::Identity();
  transformation.block<3, 3>(0, 0) = state.R.R_.cast<float>();
  transformation.block<3, 1>(0, 3) = state.p.cast<float>();

  CloudPtr world_pc(new PointCloudType());
  
  if(g_visual_map){
    static int count = -1;
    count++;
    if(count % g_pub_step != 0){
      return;
    }
    count = 0;
    if(g_visual_dense){
      pcl::transformPointCloud(*scan_undistort_full_, *world_pc, transformation);
      data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
    }else{
      pcl::transformPointCloud(*ds_undistort_, *world_pc, transformation);
      data_wrapper_->pub_cloud_world(world_pc, state.timestamp);
    }
  }

}



} // namespace END.