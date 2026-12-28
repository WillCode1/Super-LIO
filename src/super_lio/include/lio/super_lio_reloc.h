

#ifndef SUPER_LIO_RELOCATION_H_
#define SUPER_LIO_RELOCATION_H_


#include "super_lio.h"
#include <future>


namespace LI2Sup{

class SuperLIOReLoc : public SuperLIO {
public:
  SuperLIOReLoc(){};
  ~SuperLIOReLoc();

  void init() override;
  bool process() override;

private:
  struct RelocTaskResult
  {
    bool ok = false;
    Eigen::Matrix4d imu_pose = Eigen::Matrix4d::Identity();
  };

  bool kf_init() override;
  bool map_init() override;
  bool RunBackend() override { return false; }  // fixed prior map; no mapping backend
  bool AcceptObservation() override;
  void resetWindow();
  void resetTracking();
  void UpdateMap() override;
  void Output() override;

private:
  bool lost_check_enabled_ = true;
  double max_velocity_xy_ = 3.0, max_velocity_z_ = 0.8, min_match_ratio_ = 0.2;
  int velocity_fail_frames_ = 3, match_fail_frames_ = 5;
  int xy_failures_ = 0, z_failures_ = 0, match_failures_ = 0;

  BASIC::CloudPtr init_obs_data_;
  int imu_count_ = 0, frame_count_ = 0, update_delay_ = 100;
  BASIC::V3 mean_gyro_ = BASIC::V3::Zero(), mean_acce_ = BASIC::V3::Zero();

  std::future<RelocTaskResult> reloc_future_;
  bool reloc_inflight_ = false;
};

} // namespace END.

#endif


