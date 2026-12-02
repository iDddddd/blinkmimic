#include "inference/ankle_pitch_solver.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace mc_ros2 {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kGroundMm = 277.915;   // AB = g
constexpr double kCrankMm = 52.0;       // AD = a
constexpr double kCouplerMm = 278.2;    // CD = b
constexpr double kRockerMm = 45.0;      // BC = c
constexpr double kThetaZeroRad = 76.656 * kPi / 180.0;
constexpr double kCosineTolerance =
    64.0 * std::numeric_limits<double>::epsilon();
constexpr double kSingularityTolerance = 1e-12;
constexpr double kRoundTripToleranceRad = 1e-10;

bool IsPhysicalAngle(double angle_rad) {
  return std::isfinite(angle_rad) && angle_rad > 0.0 && angle_rad < kPi;
}

// Do not turn an unreachable triangle into a solution by blindly clamping.
// A triangle numerically indistinguishable from tangency is also singular.
double TriangleAngle(double cosine) {
  if (!std::isfinite(cosine) || cosine < -1.0 - kCosineTolerance ||
      cosine > 1.0 + kCosineTolerance) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  cosine = std::clamp(cosine, -1.0, 1.0);
  if (1.0 - std::abs(cosine) <= kCosineTolerance) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return std::acos(cosine);
}

double OutputAngle(double theta_rad) {
  const double bd_x = kCrankMm * std::cos(theta_rad) - kGroundMm;
  const double bd_y = kCrankMm * std::sin(theta_rad);
  const double distance = std::hypot(bd_x, bd_y);
  const double lambda = TriangleAngle(
      (distance * distance + kRockerMm * kRockerMm -
       kCouplerMm * kCouplerMm) / (2.0 * distance * kRockerMm));
  // Actual CAD assembly: phi = psi + lambda (not the other intersection).
  return std::atan2(bd_y, bd_x) + lambda;
}

// Use the same geometry as FK, rather than the rounded CAD phi_0 value.
const double kPhiZeroRad = OutputAngle(kThetaZeroRad);

}  // namespace

AnklePitchMapping AnkleMotorToPitch(double motor_rad) {
  if (!std::isfinite(motor_rad)) return {};

  const double theta_rad = kThetaZeroRad + motor_rad;
  if (!IsPhysicalAngle(theta_rad)) return {};
  const double phi_rad = OutputAngle(theta_rad);
  if (!std::isfinite(phi_rad)) return {};

  const double sin_difference = std::sin(phi_rad - theta_rad);
  const double numerator =
      kGroundMm * std::sin(theta_rad) - kRockerMm * sin_difference;
  const double denominator =
      kGroundMm * std::sin(phi_rad) - kCrankMm * sin_difference;
  if (std::abs(denominator) <= kGroundMm * kSingularityTolerance) return {};

  // q = wrap(phi_0 - phi): the joint convention is opposite to the
  // document's q = wrap(phi - phi_0), so negate dphi/dtheta as well.
  const double jacobian =
      -(kCrankMm / kRockerMm) * numerator / denominator;
  if (!std::isfinite(jacobian) || jacobian <= kSingularityTolerance) return {};

  return {
      motor_rad,
      std::remainder(kPhiZeroRad - phi_rad, 2.0 * kPi),
      jacobian,
      true,
  };
}

AnklePitchMapping AnklePitchToMotor(double pitch_rad) {
  // Targets are joint coordinates on this branch, not periodic aliases.
  if (!std::isfinite(pitch_rad) || std::abs(pitch_rad) >= kPi) return {};

  const double phi_rad = kPhiZeroRad - pitch_rad;
  const double cx = kGroundMm + kRockerMm * std::cos(phi_rad);
  const double cy = kRockerMm * std::sin(phi_rad);
  const double radius = std::hypot(cx, cy);
  const double mu = TriangleAngle(
      (radius * radius + kCrankMm * kCrankMm - kCouplerMm * kCouplerMm) /
      (2.0 * radius * kCrankMm));
  const double theta_rad = std::atan2(cy, cx) + mu;
  if (!IsPhysicalAngle(theta_rad)) return {};

  // Keep the declared neutral coordinates exactly coincident despite the
  // floating-point round trip through the triangle equations.
  const double motor_rad =
      pitch_rad == 0.0 ? 0.0 : theta_rad - kThetaZeroRad;
  AnklePitchMapping mapping = AnkleMotorToPitch(motor_rad);
  // The ACD triangle alone also admits targets on the other BCD assembly
  // branch. Validate against FK and share its Jacobian/singularity checks.
  if (!mapping.valid ||
      std::abs(mapping.pitch_rad - pitch_rad) > kRoundTripToleranceRad) {
    return {};
  }
  mapping.pitch_rad = pitch_rad;
  return mapping;
}

}  // namespace mc_ros2
