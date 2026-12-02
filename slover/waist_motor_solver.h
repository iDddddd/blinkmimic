#pragma once

namespace mc_ros2 {

struct WaistJointLimits {
  double min_pitch_rad = -0.157;  // -9 deg
  double max_pitch_rad = 0.4361111111111111;    // 25 deg
  double min_roll_rad = -0.2617993877991494;    // -15 deg
  double max_roll_rad = 0.2617993877991494;     // 15 deg
};

// Feedback may exceed command limits.
WaistJointLimits MakeWaistFeedbackLimits(
    const WaistJointLimits& limits = WaistJointLimits{});

struct WaistSolverOptions {
  int max_iterations = 50;
  double residual_tolerance = 1e-11;
  double max_step_rad = 0.25;
  double jacobian_singularity_threshold = 1e-8;
  int projection_scan_steps = 64;
  int projection_bisection_steps = 50;
};

// J = d[pitch, roll] / d[left_motor, right_motor] in hardware coordinates.
// The right hardware motor coordinate is negated internally before applying
// the global +y geometric convention.
struct WaistMotorJacobian {
  double pitch_by_left = 0.0;
  double pitch_by_right = 0.0;
  double roll_by_left = 0.0;
  double roll_by_right = 0.0;
  double determinant = 0.0;
  bool valid = false;
};

struct WaistMotorSolution {
  double left_motor_rad = 0.0;
  double right_motor_rad = 0.0;
  double pitch_rad = 0.0;
  double roll_rad = 0.0;
  WaistMotorJacobian joint_by_motor;
  double residual = 0.0;
  int iterations = 0;
  bool projected = false;
  bool valid = false;
};

struct WaistJointVelocities {
  double pitch_rad_s = 0.0;
  double roll_rad_s = 0.0;
  bool valid = false;
};

struct WaistJointEfforts {
  double pitch_nm = 0.0;
  double roll_nm = 0.0;
  bool valid = false;
};

struct WaistMotorGains {
  double left_stiffness = 0.0;
  double right_stiffness = 0.0;
  double left_damping = 0.0;
  double right_damping = 0.0;
  bool valid = false;
};

// Solve the complete two-loop geometry from measured motor angles. The
// previous joint solution selects the continuous assembly branch. Defaults to
// the expanded feedback range; explicit limits are used without expansion.
WaistMotorSolution WaistMotorToJoint(
    double left_motor_rad,
    double right_motor_rad,
    double initial_pitch_rad = 0.0,
    double initial_roll_rad = 0.0,
    const WaistJointLimits& limits = MakeWaistFeedbackLimits(),
    const WaistSolverOptions& options = WaistSolverOptions{});

// Solve motor targets for a reachable joint target. Each side has two
// mathematical roots; the root nearest that side's reference motor angle is
// selected. Unreachable, out-of-limit, or singular targets return valid=false.
WaistMotorSolution WaistJointToMotor(
    double pitch_rad,
    double roll_rad,
    double reference_left_motor_rad,
    double reference_right_motor_rad,
    const WaistJointLimits& limits = WaistJointLimits{},
    const WaistSolverOptions& options = WaistSolverOptions{});

// Clamp to joint limits, then follow the segment from the current valid joint
// pose toward the requested pose. If the request is unreachable, return the
// last reachable nonsingular point on that segment with projected=true.
// If current feedback is outside command limits, use its clipped pose as the
// segment origin, or neutral if the clipped pose is unreachable.
WaistMotorSolution ProjectWaistJointToMotor(
    double requested_pitch_rad,
    double requested_roll_rad,
    double current_pitch_rad,
    double current_roll_rad,
    double reference_left_motor_rad,
    double reference_right_motor_rad,
    const WaistJointLimits& limits = WaistJointLimits{},
    const WaistSolverOptions& options = WaistSolverOptions{});

WaistJointVelocities WaistMotorVelocityToJointVelocity(
    const WaistMotorJacobian& jacobian,
    double left_motor_rad_s,
    double right_motor_rad_s);

WaistJointEfforts WaistMotorEffortToJointEffort(
    const WaistMotorJacobian& jacobian,
    double left_motor_effort_nm,
    double right_motor_effort_nm);

// Return the diagonal of J^T K_joint J and J^T D_joint J. The hardware
// interface exposes only independent per-motor gains, so off-diagonal terms
// cannot be represented.
WaistMotorGains WaistJointGainsToMotorGains(
    const WaistMotorJacobian& jacobian,
    double pitch_stiffness,
    double roll_stiffness,
    double pitch_damping,
    double roll_damping);

}  // namespace mc_ros2
