#pragma once

namespace mc_ros2 {

// Analytic mapping between the independent ankle-pitch motor coordinate and
// the virtual ankle-pitch joint coordinate. All angles are in radians.
// Geometry: AB=277.915, AD=52, CD=278.2, BC=45 mm; theta_0=76.656 deg.
// Joint convention: q=wrap(phi_0-phi), opposite to the CAD document's q.
struct AnklePitchMapping {
  double motor_rad = 0.0;
  double pitch_rad = 0.0;
  // dq_pitch / dq_motor at motor_rad (positive on this assembly branch;
  // approximately +1.183931 at neutral). Velocity uses J, effort uses 1/J,
  // and joint-space PD gains convert to motor-space gains using J squared.
  double joint_per_motor = 0.0;
  bool valid = false;
};

// Convert measured motor position to virtual ankle-pitch position and the
// local transmission Jacobian. Uses theta=theta_0+motor_rad, 0<theta<pi,
// and the phi=psi+lambda assembly branch. Non-finite, unreachable or singular
// configurations return valid=false. Neither function enforces or clips the
// mechanical motor stops (-24 to +39 deg).
AnklePitchMapping AnkleMotorToPitch(double motor_rad);

// Convert a virtual ankle-pitch target to the motor target on the same
// physical linkage branch, using phi=phi_0-pitch_rad and theta=chi+mu.
// joint_per_motor is evaluated at the motor target. Targets outside the
// branch (including periodic aliases) return valid=false.
AnklePitchMapping AnklePitchToMotor(double pitch_rad);

}  // namespace mc_ros2
