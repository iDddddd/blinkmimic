#include "inference/waist_motor_solver.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace mc_ros2 {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kHalfSpanMm = 58.5;
constexpr double kLinkLengthSquaredMm = 55.0 * 55.0 + 43.0 * 43.0;
constexpr double kCrankLengthSquaredMm = 21.0 * 21.0 + 47.0 * 47.0;

struct Point {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct ConstraintEvaluation {
  std::array<double, 2> residual{};
  std::array<std::array<double, 2>, 2> joint_derivative{};
  std::array<double, 2> motor_derivative{};
  double max_abs_residual = std::numeric_limits<double>::infinity();
  bool finite = false;
};

bool IsFinite(double value) {
  return std::isfinite(value);
}

double Clamp(double value, double lower, double upper) {
  return std::min(std::max(value, lower), upper);
}

bool ValidLimits(const WaistJointLimits& limits) {
  return IsFinite(limits.min_pitch_rad) &&
         IsFinite(limits.max_pitch_rad) &&
         IsFinite(limits.min_roll_rad) &&
         IsFinite(limits.max_roll_rad) &&
         limits.min_pitch_rad <= limits.max_pitch_rad &&
         limits.min_roll_rad <= limits.max_roll_rad;
}

bool ValidOptions(const WaistSolverOptions& options) {
  return options.max_iterations > 0 &&
         IsFinite(options.residual_tolerance) &&
         options.residual_tolerance > 0.0 &&
         IsFinite(options.max_step_rad) && options.max_step_rad > 0.0 &&
         IsFinite(options.jacobian_singularity_threshold) &&
         options.jacobian_singularity_threshold > 0.0 &&
         options.projection_scan_steps > 0 &&
         options.projection_bisection_steps > 0;
}

Point MotorPoint(double motor_rad, double side) {
  return {
      -55.0 - 21.0 * std::cos(motor_rad) +
          47.0 * std::sin(motor_rad),
      side * kHalfSpanMm,
      -43.0 + 21.0 * std::sin(motor_rad) +
          47.0 * std::cos(motor_rad),
  };
}

Point JointPoint(double pitch_rad, double roll_rad, double side) {
  const double cos_pitch = std::cos(pitch_rad);
  const double sin_pitch = std::sin(pitch_rad);
  const double cos_roll = std::cos(roll_rad);
  const double sin_roll = std::sin(roll_rad);
  const double moving_z = 47.0 + side * kHalfSpanMm * sin_roll;
  return {
      -21.0 * cos_pitch + moving_z * sin_pitch,
      side * kHalfSpanMm * cos_roll,
      21.0 * sin_pitch + moving_z * cos_pitch,
  };
}

ConstraintEvaluation EvaluateConstraints(
    double pitch_rad,
    double roll_rad,
    double left_motor_rad,
    double right_motor_rad) {
  ConstraintEvaluation result;
  const double cos_pitch = std::cos(pitch_rad);
  const double sin_pitch = std::sin(pitch_rad);
  const double cos_roll = std::cos(roll_rad);
  const double sin_roll = std::sin(roll_rad);
  const std::array<double, 2> sides = {1.0, -1.0};
  const std::array<double, 2> hardware_motors = {
      left_motor_rad, right_motor_rad};

  for (std::size_t row = 0; row < 2; ++row) {
    const double side = sides[row];
    // The right encoder/command direction is opposite to the geometric
    // global +y convention used by the closed-chain model.
    const double motor = side * hardware_motors[row];
    const double moving_z = 47.0 + side * kHalfSpanMm * sin_roll;
    const Point joint = JointPoint(pitch_rad, roll_rad, side);
    const Point motor_point = MotorPoint(motor, side);
    const Point error = {
        joint.x - motor_point.x,
        joint.y - motor_point.y,
        joint.z - motor_point.z,
    };
    result.residual[row] =
        (error.x * error.x + error.y * error.y + error.z * error.z -
         kLinkLengthSquaredMm) /
        kLinkLengthSquaredMm;

    const Point joint_by_pitch = {
        21.0 * sin_pitch + moving_z * cos_pitch,
        0.0,
        21.0 * cos_pitch - moving_z * sin_pitch,
    };
    const Point joint_by_roll = {
        side * kHalfSpanMm * cos_roll * sin_pitch,
        -side * kHalfSpanMm * sin_roll,
        side * kHalfSpanMm * cos_roll * cos_pitch,
    };
    const Point motor_by_angle = {
        21.0 * std::sin(motor) + 47.0 * std::cos(motor),
        0.0,
        21.0 * std::cos(motor) - 47.0 * std::sin(motor),
    };
    const auto dot = [&](const Point& derivative) {
      return 2.0 *
             (error.x * derivative.x + error.y * derivative.y +
              error.z * derivative.z) /
             kLinkLengthSquaredMm;
    };
    result.joint_derivative[row][0] = dot(joint_by_pitch);
    result.joint_derivative[row][1] = dot(joint_by_roll);
    result.motor_derivative[row] = -side * dot(motor_by_angle);
  }

  result.max_abs_residual = std::max(
      std::abs(result.residual[0]), std::abs(result.residual[1]));
  result.finite = IsFinite(result.residual[0]) &&
                  IsFinite(result.residual[1]) &&
                  IsFinite(result.joint_derivative[0][0]) &&
                  IsFinite(result.joint_derivative[0][1]) &&
                  IsFinite(result.joint_derivative[1][0]) &&
                  IsFinite(result.joint_derivative[1][1]) &&
                  IsFinite(result.motor_derivative[0]) &&
                  IsFinite(result.motor_derivative[1]);
  return result;
}

WaistMotorJacobian BuildJacobian(
    const ConstraintEvaluation& evaluation,
    double singularity_threshold) {
  WaistMotorJacobian result;
  if (!evaluation.finite) return result;

  const double a = evaluation.joint_derivative[0][0];
  const double b = evaluation.joint_derivative[0][1];
  const double c = evaluation.joint_derivative[1][0];
  const double d = evaluation.joint_derivative[1][1];
  const double left = evaluation.motor_derivative[0];
  const double right = evaluation.motor_derivative[1];
  const double joint_determinant = a * d - b * c;
  if (!IsFinite(joint_determinant) ||
      std::abs(joint_determinant) <= singularity_threshold) {
    return result;
  }

  result.pitch_by_left = -d * left / joint_determinant;
  result.pitch_by_right = b * right / joint_determinant;
  result.roll_by_left = c * left / joint_determinant;
  result.roll_by_right = -a * right / joint_determinant;
  result.determinant =
      result.pitch_by_left * result.roll_by_right -
      result.pitch_by_right * result.roll_by_left;
  result.valid = IsFinite(result.pitch_by_left) &&
                 IsFinite(result.pitch_by_right) &&
                 IsFinite(result.roll_by_left) &&
                 IsFinite(result.roll_by_right) &&
                 IsFinite(result.determinant) &&
                 std::abs(result.determinant) > singularity_threshold;
  return result;
}

bool InLimits(double pitch_rad,
              double roll_rad,
              const WaistJointLimits& limits) {
  return pitch_rad >= limits.min_pitch_rad &&
         pitch_rad <= limits.max_pitch_rad &&
         roll_rad >= limits.min_roll_rad &&
         roll_rad <= limits.max_roll_rad;
}

bool SolveMotorRoot(double pitch_rad,
                    double roll_rad,
                    double side,
                    double reference_motor_rad,
                    double* motor_rad) {
  if (!motor_rad || !IsFinite(reference_motor_rad)) return false;

  const double reference_geometric_motor_rad =
      side * reference_motor_rad;
  const Point joint = JointPoint(pitch_rad, roll_rad, side);
  const Point fixed = {-55.0, side * kHalfSpanMm, -43.0};
  const Point offset = {
      joint.x - fixed.x,
      joint.y - fixed.y,
      joint.z - fixed.z,
  };
  const double cosine_coefficient =
      -21.0 * offset.x + 47.0 * offset.z;
  const double sine_coefficient =
      47.0 * offset.x + 21.0 * offset.z;
  const double target =
      (offset.x * offset.x + offset.y * offset.y + offset.z * offset.z +
       kCrankLengthSquaredMm - kLinkLengthSquaredMm) /
      2.0;
  const double magnitude =
      std::hypot(cosine_coefficient, sine_coefficient);
  if (!IsFinite(magnitude) || magnitude <= 1e-12 ||
      target < -magnitude - 1e-10 || target > magnitude + 1e-10) {
    return false;
  }

  const double phase =
      std::atan2(sine_coefficient, cosine_coefficient);
  const double delta = std::acos(
      Clamp(target / magnitude, -1.0, 1.0));
  double best = 0.0;
  double best_distance = std::numeric_limits<double>::infinity();
  for (const double base : {phase + delta, phase - delta}) {
    const double turns = std::round(
        (reference_geometric_motor_rad - base) / (2.0 * kPi));
    const double candidate = base + turns * 2.0 * kPi;
    const double distance =
        std::abs(candidate - reference_geometric_motor_rad);
    if (distance < best_distance) {
      best = candidate;
      best_distance = distance;
    }
  }
  if (!IsFinite(best)) return false;
  best *= side;
  if (std::abs(best) <= 1e-15) best = 0.0;
  *motor_rad = best;
  return true;
}

WaistMotorSolution InvalidSolution() {
  return {};
}

}  // namespace

WaistJointLimits MakeWaistFeedbackLimits(const WaistJointLimits& limits) {
  constexpr double kPitchFeedbackMarginRad = 4.0 * kPi / 180.0;
  constexpr double kRollFeedbackMarginRad = 8.0 * kPi / 180.0;
  return {limits.min_pitch_rad - kPitchFeedbackMarginRad,
          limits.max_pitch_rad + kPitchFeedbackMarginRad,
          limits.min_roll_rad - kRollFeedbackMarginRad,
          limits.max_roll_rad + kRollFeedbackMarginRad};
}

WaistMotorSolution WaistMotorToJoint(
    double left_motor_rad,
    double right_motor_rad,
    double initial_pitch_rad,
    double initial_roll_rad,
    const WaistJointLimits& limits,
    const WaistSolverOptions& options) {
  if (!IsFinite(left_motor_rad) || !IsFinite(right_motor_rad) ||
      !IsFinite(initial_pitch_rad) || !IsFinite(initial_roll_rad) ||
      !ValidLimits(limits) || !ValidOptions(options)) {
    return InvalidSolution();
  }

  if (left_motor_rad == 0.0 && right_motor_rad == 0.0 &&
      InLimits(0.0, 0.0, limits)) {
    const ConstraintEvaluation evaluation =
        EvaluateConstraints(0.0, 0.0, 0.0, 0.0);
    const WaistMotorJacobian jacobian = BuildJacobian(
        evaluation, options.jacobian_singularity_threshold);
    if (!jacobian.valid) return InvalidSolution();
    return {0.0, 0.0, 0.0, 0.0, jacobian,
            evaluation.max_abs_residual, 0, false, true};
  }

  double pitch = Clamp(
      initial_pitch_rad, limits.min_pitch_rad, limits.max_pitch_rad);
  double roll = Clamp(
      initial_roll_rad, limits.min_roll_rad, limits.max_roll_rad);
  ConstraintEvaluation evaluation;
  int iteration = 0;
  for (; iteration < options.max_iterations; ++iteration) {
    evaluation = EvaluateConstraints(
        pitch, roll, left_motor_rad, right_motor_rad);
    if (!evaluation.finite) return InvalidSolution();
    if (evaluation.max_abs_residual <= options.residual_tolerance) break;

    const double a = evaluation.joint_derivative[0][0];
    const double b = evaluation.joint_derivative[0][1];
    const double c = evaluation.joint_derivative[1][0];
    const double d = evaluation.joint_derivative[1][1];
    const double determinant = a * d - b * c;
    if (!IsFinite(determinant) ||
        std::abs(determinant) <=
            options.jacobian_singularity_threshold) {
      return InvalidSolution();
    }
    double pitch_step =
        (-d * evaluation.residual[0] + b * evaluation.residual[1]) /
        determinant;
    double roll_step =
        (c * evaluation.residual[0] - a * evaluation.residual[1]) /
        determinant;
    const double largest_step =
        std::max(std::abs(pitch_step), std::abs(roll_step));
    if (largest_step > options.max_step_rad) {
      const double scale = options.max_step_rad / largest_step;
      pitch_step *= scale;
      roll_step *= scale;
    }

    bool accepted = false;
    for (double scale = 1.0; scale >= 1.0 / 1024.0; scale *= 0.5) {
      const double candidate_pitch = Clamp(
          pitch + scale * pitch_step,
          limits.min_pitch_rad, limits.max_pitch_rad);
      const double candidate_roll = Clamp(
          roll + scale * roll_step,
          limits.min_roll_rad, limits.max_roll_rad);
      const ConstraintEvaluation candidate = EvaluateConstraints(
          candidate_pitch, candidate_roll,
          left_motor_rad, right_motor_rad);
      if (candidate.finite &&
          candidate.max_abs_residual < evaluation.max_abs_residual) {
        pitch = candidate_pitch;
        roll = candidate_roll;
        accepted = true;
        break;
      }
    }
    if (!accepted) return InvalidSolution();
  }

  evaluation = EvaluateConstraints(
      pitch, roll, left_motor_rad, right_motor_rad);
  if (!evaluation.finite ||
      evaluation.max_abs_residual > options.residual_tolerance ||
      !InLimits(pitch, roll, limits)) {
    return InvalidSolution();
  }
  const WaistMotorJacobian jacobian = BuildJacobian(
      evaluation, options.jacobian_singularity_threshold);
  if (!jacobian.valid) return InvalidSolution();
  return {
      left_motor_rad,
      right_motor_rad,
      pitch,
      roll,
      jacobian,
      evaluation.max_abs_residual,
      iteration,
      false,
      true,
  };
}

WaistMotorSolution WaistJointToMotor(
    double pitch_rad,
    double roll_rad,
    double reference_left_motor_rad,
    double reference_right_motor_rad,
    const WaistJointLimits& limits,
    const WaistSolverOptions& options) {
  if (!IsFinite(pitch_rad) || !IsFinite(roll_rad) ||
      !IsFinite(reference_left_motor_rad) ||
      !IsFinite(reference_right_motor_rad) ||
      !ValidLimits(limits) || !ValidOptions(options) ||
      !InLimits(pitch_rad, roll_rad, limits)) {
    return InvalidSolution();
  }

  double left_motor = 0.0;
  double right_motor = 0.0;
  if (!SolveMotorRoot(pitch_rad, roll_rad, 1.0,
                      reference_left_motor_rad, &left_motor) ||
      !SolveMotorRoot(pitch_rad, roll_rad, -1.0,
                      reference_right_motor_rad, &right_motor)) {
    return InvalidSolution();
  }
  const ConstraintEvaluation evaluation = EvaluateConstraints(
      pitch_rad, roll_rad, left_motor, right_motor);
  if (!evaluation.finite ||
      evaluation.max_abs_residual > options.residual_tolerance) {
    return InvalidSolution();
  }
  const WaistMotorJacobian jacobian = BuildJacobian(
      evaluation, options.jacobian_singularity_threshold);
  if (!jacobian.valid) return InvalidSolution();
  return {
      left_motor,
      right_motor,
      pitch_rad,
      roll_rad,
      jacobian,
      evaluation.max_abs_residual,
      0,
      false,
      true,
  };
}

WaistMotorSolution ProjectWaistJointToMotor(
    double requested_pitch_rad,
    double requested_roll_rad,
    double current_pitch_rad,
    double current_roll_rad,
    double reference_left_motor_rad,
    double reference_right_motor_rad,
    const WaistJointLimits& limits,
    const WaistSolverOptions& options) {
  if (!IsFinite(requested_pitch_rad) || !IsFinite(requested_roll_rad) ||
      !IsFinite(current_pitch_rad) || !IsFinite(current_roll_rad) ||
      !ValidLimits(limits) || !ValidOptions(options)) {
    return InvalidSolution();
  }
  const double target_pitch = Clamp(
      requested_pitch_rad, limits.min_pitch_rad, limits.max_pitch_rad);
  const double target_roll = Clamp(
      requested_roll_rad, limits.min_roll_rad, limits.max_roll_rad);
  const bool clamped = target_pitch != requested_pitch_rad ||
                       target_roll != requested_roll_rad;

  WaistMotorSolution target = WaistJointToMotor(
      target_pitch, target_roll,
      reference_left_motor_rad, reference_right_motor_rad,
      limits, options);
  if (target.valid) {
    target.projected = clamped;
    return target;
  }

  double start_pitch = current_pitch_rad;
  double start_roll = current_roll_rad;
  const bool current_outside = !InLimits(start_pitch, start_roll, limits);
  if (current_outside) {
    start_pitch = Clamp(start_pitch, limits.min_pitch_rad, limits.max_pitch_rad);
    start_roll = Clamp(start_roll, limits.min_roll_rad, limits.max_roll_rad);
  }
  WaistMotorSolution best = WaistJointToMotor(
      start_pitch, start_roll,
      reference_left_motor_rad, reference_right_motor_rad,
      limits, options);
  // Feedback can be valid outside command limits. Keep the projection anchor
  // inside the command workspace, falling back to neutral if clipping is infeasible.
  if (!best.valid && current_outside) {
    start_pitch = 0.0;
    start_roll = 0.0;
    best = WaistJointToMotor(
        start_pitch, start_roll,
        reference_left_motor_rad, reference_right_motor_rad, limits, options);
  }
  if (!best.valid) return InvalidSolution();
  best.projected = true;

  double lower_fraction = 0.0;
  double upper_fraction = 1.0;
  bool bracketed = false;
  for (int step = 1; step <= options.projection_scan_steps; ++step) {
    const double fraction =
        static_cast<double>(step) / options.projection_scan_steps;
    const double pitch = start_pitch + fraction * (target_pitch - start_pitch);
    const double roll = start_roll + fraction * (target_roll - start_roll);
    WaistMotorSolution candidate = WaistJointToMotor(
        pitch, roll, reference_left_motor_rad, reference_right_motor_rad,
        limits, options);
    if (!candidate.valid) {
      upper_fraction = fraction;
      bracketed = true;
      break;
    }
    lower_fraction = fraction;
    best = candidate;
    best.projected = true;
  }
  if (!bracketed) return best;

  for (int step = 0; step < options.projection_bisection_steps; ++step) {
    const double fraction = 0.5 * (lower_fraction + upper_fraction);
    const double pitch = start_pitch + fraction * (target_pitch - start_pitch);
    const double roll = start_roll + fraction * (target_roll - start_roll);
    WaistMotorSolution candidate = WaistJointToMotor(
        pitch, roll, reference_left_motor_rad, reference_right_motor_rad,
        limits, options);
    if (candidate.valid) {
      lower_fraction = fraction;
      best = candidate;
      best.projected = true;
    } else {
      upper_fraction = fraction;
    }
  }
  return best;
}

WaistJointVelocities WaistMotorVelocityToJointVelocity(
    const WaistMotorJacobian& jacobian,
    double left_motor_rad_s,
    double right_motor_rad_s) {
  if (!jacobian.valid || !IsFinite(left_motor_rad_s) ||
      !IsFinite(right_motor_rad_s)) {
    return {};
  }
  const double pitch =
      jacobian.pitch_by_left * left_motor_rad_s +
      jacobian.pitch_by_right * right_motor_rad_s;
  const double roll =
      jacobian.roll_by_left * left_motor_rad_s +
      jacobian.roll_by_right * right_motor_rad_s;
  return {pitch, roll, IsFinite(pitch) && IsFinite(roll)};
}

WaistJointEfforts WaistMotorEffortToJointEffort(
    const WaistMotorJacobian& jacobian,
    double left_motor_effort_nm,
    double right_motor_effort_nm) {
  if (!jacobian.valid || !IsFinite(left_motor_effort_nm) ||
      !IsFinite(right_motor_effort_nm) ||
      std::abs(jacobian.determinant) <= 1e-12) {
    return {};
  }
  const double pitch =
      (jacobian.roll_by_right * left_motor_effort_nm -
       jacobian.roll_by_left * right_motor_effort_nm) /
      jacobian.determinant;
  const double roll =
      (-jacobian.pitch_by_right * left_motor_effort_nm +
       jacobian.pitch_by_left * right_motor_effort_nm) /
      jacobian.determinant;
  return {pitch, roll, IsFinite(pitch) && IsFinite(roll)};
}

WaistMotorGains WaistJointGainsToMotorGains(
    const WaistMotorJacobian& jacobian,
    double pitch_stiffness,
    double roll_stiffness,
    double pitch_damping,
    double roll_damping) {
  if (!jacobian.valid || !IsFinite(pitch_stiffness) ||
      !IsFinite(roll_stiffness) || !IsFinite(pitch_damping) ||
      !IsFinite(roll_damping) || pitch_stiffness < 0.0 ||
      roll_stiffness < 0.0 || pitch_damping < 0.0 ||
      roll_damping < 0.0) {
    return {};
  }
  const double left_stiffness =
      pitch_stiffness * jacobian.pitch_by_left *
          jacobian.pitch_by_left +
      roll_stiffness * jacobian.roll_by_left * jacobian.roll_by_left;
  const double right_stiffness =
      pitch_stiffness * jacobian.pitch_by_right *
          jacobian.pitch_by_right +
      roll_stiffness * jacobian.roll_by_right * jacobian.roll_by_right;
  const double left_damping =
      pitch_damping * jacobian.pitch_by_left *
          jacobian.pitch_by_left +
      roll_damping * jacobian.roll_by_left * jacobian.roll_by_left;
  const double right_damping =
      pitch_damping * jacobian.pitch_by_right *
          jacobian.pitch_by_right +
      roll_damping * jacobian.roll_by_right * jacobian.roll_by_right;
  const bool valid = IsFinite(left_stiffness) &&
                     IsFinite(right_stiffness) &&
                     IsFinite(left_damping) && IsFinite(right_damping);
  return {left_stiffness, right_stiffness,
          left_damping, right_damping, valid};
}

}  // namespace mc_ros2
