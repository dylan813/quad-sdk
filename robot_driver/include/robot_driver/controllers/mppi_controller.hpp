#ifndef MPPI_CONTROLLER_H
#define MPPI_CONTROLLER_H

#include <robot_mppi.h>

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <optional>
#include <robot_driver/controllers/leg_controller.hpp>
#include <string>
#include <thread>

//! Velocity oscillation of the thigh joints, as muscle_mppi's logs measure it.
/*!
   Per thigh, the RMS of the second difference of its velocity over successive
   states (rad/s): near zero for smooth motion, large when it alternates from
   state to state.
*/
class ThighJitter {
 public:
  /// Add a state; time is its stamp (ns)
  void add(const RobotState& state, int64_t time);

  /// The worst thigh's jitter since the last call
  double take();

 private:
  static constexpr int kThighs = 4;

  /// Velocities and stamps of the last two states, newest first
  double velocity_[2][kThighs] = {};
  int64_t time_[2] = {};

  double sum_[kThighs] = {};
  int count_ = 0;
};

//! Runs a muscle_mppi task (robot_mppi.h) as a leg controller.
/*!
   A worker thread solves MPPI once per task dt of the robot state's clock; the
   driver's loop sends the newest command. Each time the robot stands
   (enters READY) a run starts: the driver holds the stand pose for stand_time,
   then MPPI has the robot until the task completes or its sim_duration
   elapses, then the driver holds the stand pose again.
*/
class MppiController : public LegController {
 public:
  /**
   * @brief Constructor for MppiController
   * @param[in] actuation Which muscle_mppi variant drives the joints
   * @return Constructed object of type MppiController
   */
  MppiController(rclcpp::Node::SharedPtr node, const std::string& robot_ns,
                 std::shared_ptr<quad_utils::QuadKD2> quadKD,
                 Actuation actuation);

  ~MppiController();

  /**
   * @brief Hand the state to the worker and load its newest command
   * @return False, so that the driver holds the stand pose, while there is no
   * fresh command
   */
  bool computeLegCommandArray(
      const quad_msgs::msg::RobotState& robot_state_msg,
      quad_msgs::msg::LegCommandArray& leg_command_array_msg,
      quad_msgs::msg::GRFArray& grf_array_msg);

 private:
  /// Worker thread: one run after another
  void work();

  /// One run, from the robot standing up to the end of the task
  void run(RobotMPPI& mppi);

  const Actuation actuation_;

  /// Task name and cost ("joint" or "activation") in muscle_mppi's task file
  std::string task_, cost_;

  /// Task file relative to muscle_mppi or absolute; empty for the variant's own
  std::string task_file_;

  /// Time to hold the stand pose before MPPI takes over (s)
  double stand_time_;

  /// Guards everything below; state_arrived_ signals a new state or stop_
  std::mutex mutex_;
  std::condition_variable state_arrived_;
  bool stop_ = false;

  /// Newest state and its stamp (ns)
  RobotState state_;
  int64_t state_time_ = 0;
  ThighJitter jitter_;

  /// Times the robot has stood, the stamp of the last (ns), and which of them
  /// the last run was for
  int stands_ = 0;
  int run_stand_ = 0;
  int64_t stand_start_ = 0;

  /// Newest command, empty outside a run, and the stamp of its state (ns)
  std::optional<MotorCommand> command_;
  int64_t command_time_ = 0;

  /// Last, so that it starts once the members it uses exist
  std::thread worker_;
};

#endif  // MPPI_CONTROLLER_H
