#include "robot_driver/controllers/mppi_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "robot_driver/robot_driver_utils.hpp"

namespace {

/// Age at which a command is no longer sent, and the gap between states that
/// means the robot left READY (ns)
constexpr int64_t kMaxAge = 100'000'000;

/// Joints per leg: abad, hip, knee (muscle_mppi: hip, thigh, calf)
constexpr int kLegJoints = 3;

/// muscle_mppi's leg (FR, FL, RR, RL) for each quad-sdk leg (FL, BL, FR, BR)
constexpr int kMppiLeg[] = {1, 3, 0, 2};

int64_t toNanoseconds(double seconds) { return std::llround(seconds * 1e9); }

int mppiJoint(int leg, int joint) { return kLegJoints * kMppiLeg[leg] + joint; }

RobotState toMppiState(const quad_msgs::msg::RobotState& msg) {
  const auto& pose = msg.body.pose;
  const auto& twist = msg.body.twist;

  RobotState state;
  state.pos[0] = pose.position.x;
  state.pos[1] = pose.position.y;
  state.pos[2] = pose.position.z;
  state.quat[0] = pose.orientation.w;
  state.quat[1] = pose.orientation.x;
  state.quat[2] = pose.orientation.y;
  state.quat[3] = pose.orientation.z;

  // Linear velocity in the world frame, angular in the body frame, in both
  state.vel[0] = twist.linear.x;
  state.vel[1] = twist.linear.y;
  state.vel[2] = twist.linear.z;
  state.gyro[0] = twist.angular.x;
  state.gyro[1] = twist.angular.y;
  state.gyro[2] = twist.angular.z;

  for (int i = 0; i < NUM_JOINTS; ++i) {
    const int j = mppiJoint(i / kLegJoints, i % kLegJoints);
    state.q[j] = msg.joints.position.at(i);
    state.dq[j] = msg.joints.velocity.at(i);
  }

  state.valid = true;
  return state;
}

}  // namespace

void ThighJitter::add(const RobotState& state, int64_t time) {
  if (time == time_[0]) return;  // the driver's loop can see a state twice

  // Only over evenly spaced states: a dropped one would look like oscillation
  const bool even = time - time_[0] == time_[0] - time_[1];
  count_ += even;

  for (int i = 0; i < kThighs; ++i) {
    const double velocity = state.dq[kLegJoints * i + 1];
    const double change = velocity - 2.0 * velocity_[0][i] + velocity_[1][i];
    if (even) sum_[i] += change * change;
    velocity_[1][i] = velocity_[0][i];
    velocity_[0][i] = velocity;
  }
  time_[1] = time_[0];
  time_[0] = time;
}

double ThighJitter::take() {
  const double worst = *std::max_element(sum_, sum_ + kThighs);
  const double rms = count_ > 0 ? std::sqrt(worst / count_) : 0.0;
  std::fill(sum_, sum_ + kThighs, 0.0);
  count_ = 0;
  return rms;
}

MppiController::MppiController(rclcpp::Node::SharedPtr node,
                               const std::string& robot_ns,
                               std::shared_ptr<quad_utils::QuadKD2> quadKD,
                               Actuation actuation)
    : LegController(node, robot_ns, quadKD), actuation_(actuation) {
  quad_utils::loadROSParamDefault(node_, "robot_driver.mppi.task", task_,
                                  std::string("walk"));
  quad_utils::loadROSParamDefault(node_, "robot_driver.mppi.cost", cost_,
                                  std::string("joint"));
  quad_utils::loadROSParamDefault(node_, "robot_driver.mppi.task_file",
                                  task_file_, std::string());
  quad_utils::loadROSParamDefault(node_, "robot_driver.mppi.stand_time",
                                  stand_time_, 1.0);

  worker_ = std::thread(&MppiController::work, this);
}

MppiController::~MppiController() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  state_arrived_.notify_one();
  worker_.join();
}

bool MppiController::computeLegCommandArray(
    const quad_msgs::msg::RobotState& robot_state_msg,
    quad_msgs::msg::LegCommandArray& leg_command_array_msg,
    quad_msgs::msg::GRFArray& /*grf_array_msg*/) {
  const RobotState state = toMppiState(robot_state_msg);
  const int64_t now = rclcpp::Time(robot_state_msg.header.stamp).nanoseconds();

  std::optional<MotorCommand> command;
  int64_t age;
  {
    std::lock_guard<std::mutex> lock(mutex_);

    // The driver only calls this in READY, so a gap means it just stood up
    if (std::abs(now - state_time_) > kMaxAge) {
      ++stands_;
      stand_start_ = now;
      command_.reset();
    }

    state_ = state;
    state_time_ = now;
    jitter_.add(state, now);
    command = command_;
    age = now - command_time_;
  }
  state_arrived_.notify_one();

  if (!command) return false;
  if (age > kMaxAge) {
    RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 1000,
                         "MPPI's last command is %.0f ms old, holding the "
                         "stand pose",
                         age / 1e6);
    return false;
  }

  leg_command_array_msg.leg_commands.resize(num_feet_);
  for (int leg = 0; leg < num_feet_; ++leg) {
    auto& motors = leg_command_array_msg.leg_commands.at(leg).motor_commands;
    motors.resize(kLegJoints);
    for (int joint = 0; joint < kLegJoints; ++joint) {
      const int j = mppiJoint(leg, joint);
      // Without a position loop the target is kPosStopF, far outside the joint
      const double target = command->q[j] == kPosStopF ? 0.0 : command->q[j];
      robot_driver_utils::loadMotorCommandMsg(target, 0, command->tau[j],
                                              command->kp[j], command->kd[j],
                                              motors.at(joint));
    }
  }
  return true;
}

void MppiController::work() {
  try {
    const std::optional<CostType> cost = parse_cost_type(cost_);
    if (!cost) {
      throw std::invalid_argument("robot_driver.mppi.cost is '" + cost_ +
                                  "', expected joint or activation");
    }

    while (true) {
      // Built on this thread, which its OpenMP settings apply to, and anew for
      // every run, so that the task starts over
      const auto mppi = make_robot_mppi(actuation_, task_,
                                        repo_path(task_file_), *cost);
      RCLCPP_INFO(node_->get_logger(),
                  "MPPI ready: task %s, %s cost, %d policy samples",
                  task_.c_str(), cost_.c_str(),
                  mppi->task().policy.num_samples);
      run(*mppi);

      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) return;
    }
  } catch (const std::exception& e) {
    RCLCPP_FATAL(node_->get_logger(),
                 "MPPI stopped, the robot will only stand: %s", e.what());
    std::lock_guard<std::mutex> lock(mutex_);
    command_.reset();
  }
}

void MppiController::run(RobotMPPI& mppi) {
  using Clock = std::chrono::steady_clock;
  const TaskConfigBase& task = mppi.task();
  const int64_t dt = toNanoseconds(task.dt);

  // The mutex is held except while planning and logging
  std::unique_lock<std::mutex> lock(mutex_);
  const auto interrupted = [&] { return stop_ || stands_ != run_stand_; };
  state_arrived_.wait(lock, interrupted);
  run_stand_ = stands_;

  const int64_t start =
      std::max(stand_start_ + toNanoseconds(stand_time_), state_time_);
  int64_t next_solve = start;
  int solves = 0, missed = 0;
  double solve_sum = 0.0, solve_max = 0.0;  // ms

  while (true) {
    state_arrived_.wait(
        lock, [&] { return interrupted() || state_time_ >= next_solve; });
    if (interrupted()) return;
    if (solves == 0) jitter_.take();  // discard the stand pose's

    const RobotState state = state_;
    const double t = (state_time_ - start) / 1e9;

    lock.unlock();
    const auto solve_start = Clock::now();
    mppi.plan(state);
    const double solve_ms = std::chrono::duration<double, std::milli>(
                                Clock::now() - solve_start)
                                .count();
    lock.lock();
    if (interrupted()) return;

    command_ = mppi.command(state_);
    command_time_ = state_time_;

    // Steps that passed during the solve are skipped, not made up
    next_solve += dt;
    for (; state_time_ >= next_solve; next_solve += dt) ++missed;

    ++solves;
    solve_sum += solve_ms;
    solve_max = std::max(solve_max, solve_ms);

    const bool complete =
        task.end_on == TaskEnd::Success && mppi.task_success();
    const bool ended = complete || t >= task.sim_duration;
    if (ended) command_.reset();
    const bool report = solves % 100 == 0 || ended;
    const double jitter = report ? jitter_.take() : 0.0;

    lock.unlock();
    if (solves == 1) RCLCPP_INFO(node_->get_logger(), "MPPI took over");
    if (report) {
      RCLCPP_INFO(node_->get_logger(),
                  "MPPI t=%.1f s, x=%.2f y=%.2f z=%.3f m, solve avg %.1f max "
                  "%.1f ms, %d of %d steps missed, thigh jitter %.2f rad/s",
                  t, state.pos[0], state.pos[1], state.pos[2],
                  solve_sum / solves, solve_max, missed, solves + missed,
                  jitter);
    }
    if (ended) {
      RCLCPP_INFO(node_->get_logger(), "MPPI %s, holding the stand pose",
                  complete ? "task complete" : "out of time");
      return;
    }
    lock.lock();
  }
}
