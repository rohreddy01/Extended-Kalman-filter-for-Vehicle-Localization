"""
Implementation of Extended Kalman filter for Localization
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import os

# Base directory of this script
base_dir = os.path.dirname(__file__)

# Create plots folder
plot_dir = os.path.join(base_dir, "plots")
os.makedirs(plot_dir, exist_ok=True)

# Create output folder
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)


np.random.seed(50)


DT       = 0.1       # 10 Hz 
DURATION = 120.0     # 120 seconds
N        = int(DURATION / DT) #total steps

# Sensor frequencies
IMU_HZ    = 100      # 100 Hz
ODOM_HZ   = 10       # 10 Hz
GNSS_HZ   = 1        # 1 Hz

IMU_EVERY  = int((1/IMU_HZ)  / DT * 10)  # every step (DT=0.1, IMU=0.01 → subsample)
ODOM_EVERY = 1                             # every DT step (10 Hz = DT)
GNSS_EVERY = int(1.0 / DT)               # every 10 steps (1 Hz)

# Noise parameters 
IMU_ACCEL_NOISE  = 0.3   # m/s^2
IMU_GYRO_NOISE   = 0.02   # rad/s
ODOM_SPEED_NOISE = 0.1    # m/s
ODOM_YAW_NOISE   = 0.01   # rad/s
GNSS_POS_NOISE   = 3.0    # m (1-sigma)

def generate_trajectory():
    t   = np.arange(N) * DT
    px  = np.zeros(N)  #global position
    py  = np.zeros(N)  #global position
    psi = np.zeros(N)  # heading angle
    vx  = np.zeros(N)  # longitudinal speed
    ax  = np.zeros(N)  # longitudinal accel
    yr  = np.zeros(N)  # yaw rate

    # Define maneuver segments
    for i in range(N):
        ti = t[i]
        if ti < 10:                     # accelerate on straight
            vx[i]  = 5.0 * (ti/10)
            yr[i]  = 0.0
        elif ti < 20:                   # constant speed
            vx[i]  = 5.0
            yr[i]  = 0.0
        elif ti < 35:                   # left turn
            vx[i]  = 5.0
            yr[i]  = 0.15
        elif ti < 50:                   # right turn
            vx[i]  = 5.0
            yr[i]  = -0.15
        elif ti < 60:                   # straight
            vx[i]  = 5.0
            yr[i]  = 0.0
        elif ti < 75:                   # wide left arc
            vx[i]  = 6.0
            yr[i]  = 0.10
        elif ti < 90:                   # slow down + curve
            vx[i]  = 4.0
            yr[i]  = -0.12
        else:                           # return straight
            vx[i]  = 5.0 * (1 - (ti-90)/30)
            yr[i]  = 0.0

        if i > 0:
            psi[i] = psi[i-1] + yr[i-1] * DT
            px[i]  = px[i-1]  + vx[i-1] * np.cos(psi[i-1]) * DT
            py[i]  = py[i-1]  + vx[i-1] * np.sin(psi[i-1]) * DT
        ax[i] = (vx[i] - vx[i-1]) / DT if i > 0 else 0.0

    vy = np.zeros(N)  # assume no lateral slip (bicycle model)
    return t, px, py, psi, vx, vy, ax, yr

# ─────────────────────────────────────────────
#  Sensor Simulation
# ─────────────────────────────────────────────
def simulate_sensors(px, py, psi, vx, vy, ax, yr):
    imu_accel, imu_gyro, odom_speed, odom_yaw, gnss_x, gnss_y = [], [], [], [], [], []
    gnss_times = []

    for i in range(N):
        # IMU: always available (high rate, but we log at DT)
        imu_accel.append(ax[i] + np.random.normal(0, IMU_ACCEL_NOISE))
        imu_gyro.append(yr[i]  + np.random.normal(0, IMU_GYRO_NOISE))
        # Odometry
        odom_speed.append(vx[i] + np.random.normal(0, ODOM_SPEED_NOISE))
        odom_yaw.append(yr[i]   + np.random.normal(0, ODOM_YAW_NOISE))
        # GNSS
        if i % GNSS_EVERY == 0:
            gnss_x.append(px[i] + np.random.normal(0, GNSS_POS_NOISE))
            gnss_y.append(py[i] + np.random.normal(0, GNSS_POS_NOISE))
            gnss_times.append(i)

    return (np.array(imu_accel), np.array(imu_gyro),
            np.array(odom_speed), np.array(odom_yaw),
            np.array(gnss_x), np.array(gnss_y), gnss_times)

class VehicleEKF:
    """
    State: [px, py, psi, vx, vy]  (5D)
    Control input: [ax_imu, yr_imu]
    """
    def __init__(self):
        self.x = np.zeros(5)   # state
        self.P = np.diag([10**2, 10**2, (np.pi)**2, 5**2, 5**2])  # initial covariance

        # Process noise covariance Q
        self.Q = np.diag([
            0.05**2,  # px noise
            0.05**2,  # py noise
            0.005**2, # heading noise
            0.5**2,   # vx noise
            0.1**2,   # vy noise
        ])

        # Measurement noise for GNSS (2D position)
        self.R_gnss = np.diag([GNSS_POS_NOISE**2, GNSS_POS_NOISE**2])

        # Measurement noise for Odometry (speed + yaw rate)
        self.R_odom = np.diag([ODOM_SPEED_NOISE**2, ODOM_YAW_NOISE**2])

    def predict(self, ax_imu, yr_imu, dt=DT):
        """Prediction step using IMU as control input (dead reckoning)."""
        px, py, psi, vx, vy = self.x

        # State transition (nonlinear)
        px_new  = px + (vx * np.cos(psi) - vy * np.sin(psi)) * dt
        py_new  = py + (vx * np.sin(psi) + vy * np.cos(psi)) * dt
        psi_new = psi + yr_imu * dt
        vx_new  = vx + ax_imu * dt
        vy_new  = vy  # no lateral force model; could add slip

        self.x = np.array([px_new, py_new, psi_new, vx_new, vy_new])

        # Jacobian of state transition F = df/dx
        F = np.eye(5)
        F[0, 2] = (-vx * np.sin(psi) - vy * np.cos(psi)) * dt
        F[0, 3] =  np.cos(psi) * dt
        F[0, 4] = -np.sin(psi) * dt
        F[1, 2] = ( vx * np.cos(psi) - vy * np.sin(psi)) * dt
        F[1, 3] =  np.sin(psi) * dt
        F[1, 4] =  np.cos(psi) * dt

        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy()

    def update_gnss(self, z_gnss):
        """Update with GNSS position measurement [px, py]."""
        H = np.zeros((2, 5))
        H[0, 0] = 1.0
        H[1, 1] = 1.0

        y = z_gnss - H @ self.x
        S = H @ self.P @ H.T + self.R_gnss
        K = self.P @ H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R_gnss @ K.T
        return self.x.copy()

    def update_odometry(self, speed_meas, yaw_rate_meas):
        """Update with wheel odometry: [longitudinal_speed, yaw_rate]."""
        psi = self.x[2]
        vx  = self.x[3]
        vy  = self.x[4]

        # Measurement function: h(x) = [sqrt(vx^2+vy^2), yr_imu] — approximate as [vx, ...]
        # For simplicity: observe vx directly (valid for low slip) and yaw rate via heading change
        H = np.zeros((2, 5))
        H[0, 3] = 1.0  # speed ≈ vx (low slip)
        H[1, 2] = 0.0  # yaw rate not in state directly; handled in predict

        # For odometry speed only (1D)
        H_speed = np.zeros((1, 5))
        H_speed[0, 3] = 1.0

        z = np.array([speed_meas])
        y = z - H_speed @ self.x
        S = H_speed @ self.P @ H_speed.T + np.array([[self.R_odom[0,0]]])
        K = self.P @ H_speed.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(5) - K @ H_speed
        self.P = I_KH @ self.P @ I_KH.T + K @ np.array([[self.R_odom[0,0]]]) @ K.T
        return self.x.copy()

# ─────────────────────────────────────────────
#  Dead Reckoning (IMU only, no fusion)
# ─────────────────────────────────────────────
class DeadReckoning:
    def __init__(self):
        self.x = np.zeros(5)

    def step(self, ax_imu, yr_imu, dt=DT):
        px, py, psi, vx, vy = self.x
        px_new  = px + vx * np.cos(psi) * dt
        py_new  = py + vx * np.sin(psi) * dt
        psi_new = psi + yr_imu * dt
        vx_new  = vx + ax_imu * dt
        self.x  = np.array([px_new, py_new, psi_new, vx_new, vy])
        return self.x.copy()

# ─────────────────────────────────────────────
#  Run Simulation
# ─────────────────────────────────────────────
print("Generating ground truth trajectory...")
t, px_gt, py_gt, psi_gt, vx_gt, vy_gt, ax_gt, yr_gt = generate_trajectory()

print("Simulating sensor measurements...")
(imu_accel, imu_gyro, odom_speed, odom_yaw,
 gnss_x, gnss_y, gnss_times) = simulate_sensors(px_gt, py_gt, psi_gt, vx_gt, vy_gt, ax_gt, yr_gt)

print("Running EKF...")
ekf = VehicleEKF()
ekf.x = np.array([px_gt[0], py_gt[0], psi_gt[0], vx_gt[0], 0.0])

dr  = DeadReckoning()
dr.x = ekf.x.copy()

ekf_states = np.zeros((N, 5))
dr_states  = np.zeros((N, 5))
gnss_idx   = 0

for i in range(N):
    # Predict (IMU)
    ekf.predict(imu_accel[i], imu_gyro[i])
    dr.step(imu_accel[i], imu_gyro[i])

    # Update with odometry (10 Hz)
    ekf.update_odometry(odom_speed[i], odom_yaw[i])

    # Update with GNSS (1 Hz)
    if gnss_idx < len(gnss_times) and gnss_times[gnss_idx] == i:
        ekf.update_gnss(np.array([gnss_x[gnss_idx], gnss_y[gnss_idx]]))
        gnss_idx += 1

    ekf_states[i] = ekf.x
    dr_states[i]  = dr.x

# ─────────────────────────────────────────────
#  Error Analysis
# ─────────────────────────────────────────────
ekf_pos_err = np.sqrt((ekf_states[:,0]-px_gt)**2 + (ekf_states[:,1]-py_gt)**2)
dr_pos_err  = np.sqrt((dr_states[:,0] -px_gt)**2 + (dr_states[:,1] -py_gt)**2)
gnss_pos_err = np.sqrt((gnss_x - px_gt[gnss_times])**2 + (gnss_y - py_gt[gnss_times])**2)

ekf_head_err = np.abs(np.unwrap(ekf_states[:,2]) - np.unwrap(psi_gt)) * 180/np.pi
dr_head_err  = np.abs(np.unwrap(dr_states[:,2])  - np.unwrap(psi_gt)) * 180/np.pi

print(f"\n{'='*50}")
print(f"  PERFORMANCE SUMMARY")
print(f"{'='*50}")
print(f"  EKF  - Mean Pos Error: {ekf_pos_err.mean():.3f} m | Max: {ekf_pos_err.max():.3f} m | RMSE: {np.sqrt(np.mean(ekf_pos_err**2)):.3f} m")
print(f"  DR   - Mean Pos Error: {dr_pos_err.mean():.3f} m  | Max: {dr_pos_err.max():.3f} m  | RMSE: {np.sqrt(np.mean(dr_pos_err**2)):.3f} m")
print(f"  GNSS - Mean Pos Error: {gnss_pos_err.mean():.3f} m | Max: {gnss_pos_err.max():.3f} m | RMSE: {np.sqrt(np.mean(gnss_pos_err**2)):.3f} m")
print(f"  EKF Heading RMSE: {np.sqrt(np.mean(ekf_head_err**2)):.3f} deg")
print(f"  DR  Heading RMSE: {np.sqrt(np.mean(dr_head_err**2)):.3f} deg")

# Save stats for report
stats = {
    'ekf_mean': ekf_pos_err.mean(),
    'ekf_max': ekf_pos_err.max(),
    'ekf_rmse': np.sqrt(np.mean(ekf_pos_err**2)),
    'dr_mean': dr_pos_err.mean(),
    'dr_max': dr_pos_err.max(),
    'dr_rmse': np.sqrt(np.mean(dr_pos_err**2)),
    'gnss_mean': gnss_pos_err.mean(),
    'gnss_max': gnss_pos_err.max(),
    'gnss_rmse': np.sqrt(np.mean(gnss_pos_err**2)),
    'ekf_head_rmse': np.sqrt(np.mean(ekf_head_err**2)),
    'dr_head_rmse': np.sqrt(np.mean(dr_head_err**2)),
}

# ─────────────────────────────────────────────
#  Plotting
# ─────────────────────────────────────────────

# --- Figure 1: Trajectory ---
fig, ax = plt.subplots(figsize=(11, 7))
ax.plot(px_gt, py_gt, 'k-', lw=2.5, label='Ground Truth', zorder=5)
ax.plot(ekf_states[:,0], ekf_states[:,1], 'b-', lw=1.5, alpha=0.9, label='EKF (fused)', zorder=4)
ax.plot(dr_states[:,0],  dr_states[:,1],  'r--', lw=1.2, alpha=0.7, label='Dead Reckoning (IMU only)', zorder=3)
ax.scatter(gnss_x, gnss_y, c='green', s=20, alpha=0.6, label=f'GNSS ({len(gnss_x)} fixes)', zorder=2)
ax.scatter([px_gt[0]], [py_gt[0]], c='black', s=100, marker='*', zorder=6, label='Start')
ax.set_xlabel('East Position [m]', fontsize=12)
ax.set_ylabel('North Position [m]', fontsize=12)
ax.set_title('Vehicle Localization — Trajectory Comparison', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'fig1_trajectory.png'),
            dpi=150, bbox_inches='tight')

plt.close()
print("Saved fig1_trajectory.png")

# --- Figure 2: Position Error Over Time ---
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

axes[0].plot(t, ekf_pos_err, 'b-', lw=1.5, label='EKF Fusion')
axes[0].plot(t, dr_pos_err,  'r--', lw=1.2, alpha=0.8, label='Dead Reckoning')
axes[0].axvline(x=0, color='g', alpha=0.3)
for gt in gnss_times:
    axes[0].axvline(x=gt*DT, color='green', alpha=0.15, lw=0.8)
axes[0].set_ylabel('Position Error [m]', fontsize=11)
axes[0].set_title('Position Error vs Time  (green lines = GNSS fix)', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(0, max(dr_pos_err.max()*1.05, 5))

axes[1].plot(t, ekf_head_err, 'b-', lw=1.5, label='EKF Fusion')
axes[1].plot(t, dr_head_err,  'r--', lw=1.2, alpha=0.8, label='Dead Reckoning')
axes[1].set_xlabel('Time [s]', fontsize=11)
axes[1].set_ylabel('Heading Error [deg]', fontsize=11)
axes[1].set_title('Heading Error vs Time', fontsize=12, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'fig2_errors.png'),
            dpi=150, bbox_inches='tight')

plt.close()
print("Saved fig2_errors.png")

# --- Figure 3: Sensor Fusion Breakdown ---
fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

axes[0].plot(t, ax_gt, 'k-', lw=1.5, label='True acceleration')
axes[0].plot(t, imu_accel, 'r-', lw=0.8, alpha=0.5, label='IMU measurement')
axes[0].set_ylabel('Accel [m/s²]', fontsize=10)
axes[0].set_title('IMU Accelerometer', fontsize=11)
axes[0].legend(fontsize=9)
axes[0].grid(True, alpha=0.3)

axes[1].plot(t, yr_gt, 'k-', lw=1.5, label='True yaw rate')
axes[1].plot(t, imu_gyro, 'orange', lw=0.8, alpha=0.5, label='Gyroscope')
axes[1].plot(t, odom_yaw, 'purple', lw=0.8, alpha=0.5, label='Wheel odometry')
axes[1].set_ylabel('Yaw Rate [rad/s]', fontsize=10)
axes[1].set_title('Yaw Rate Sensors', fontsize=11)
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)

axes[2].plot(t, vx_gt, 'k-', lw=1.5, label='True speed')
axes[2].plot(t, ekf_states[:,3], 'b-', lw=1.2, alpha=0.9, label='EKF speed estimate')
axes[2].plot(t, odom_speed, 'g-', lw=0.8, alpha=0.5, label='Odometer')
axes[2].set_xlabel('Time [s]', fontsize=11)
axes[2].set_ylabel('Speed [m/s]', fontsize=10)
axes[2].set_title('Longitudinal Speed', fontsize=11)
axes[2].legend(fontsize=9)
axes[2].grid(True, alpha=0.3)

plt.suptitle('Sensor Data vs EKF Estimates', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'fig3_sensors.png'),
            dpi=150, bbox_inches='tight')

plt.close()
print("Saved fig3_sensors.png")

# --- Figure 4: RMSE Bar Chart ---
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

methods = ['Dead\nReckoning\n(IMU only)', 'GNSS\n(raw)', 'EKF\nFusion']
pos_rmse = [stats['dr_rmse'], stats['gnss_rmse'], stats['ekf_rmse']]
colors = ['#e74c3c', '#2ecc71', '#3498db']
bars = axes[0].bar(methods, pos_rmse, color=colors, width=0.5, edgecolor='black')
axes[0].set_ylabel('RMSE [m]', fontsize=12)
axes[0].set_title('Position RMSE Comparison', fontsize=12, fontweight='bold')
axes[0].grid(True, axis='y', alpha=0.3)
for bar, val in zip(bars, pos_rmse):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{val:.2f}m', ha='center', va='bottom', fontweight='bold', fontsize=10)

head_rmse = [stats['dr_head_rmse'], None, stats['ekf_head_rmse']]
methods2 = ['Dead\nReckoning', 'GNSS\n(N/A)', 'EKF\nFusion']
colors2 = ['#e74c3c', '#cccccc', '#3498db']
bars2 = axes[1].bar(methods2, [stats['dr_head_rmse'], 0, stats['ekf_head_rmse']],
                    color=colors2, width=0.5, edgecolor='black')
axes[1].set_ylabel('RMSE [degrees]', fontsize=12)
axes[1].set_title('Heading RMSE Comparison', fontsize=12, fontweight='bold')
axes[1].grid(True, axis='y', alpha=0.3)
for bar, val in zip(bars2, [stats['dr_head_rmse'], None, stats['ekf_head_rmse']]):
    if val is not None:
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f'{val:.2f}°', ha='center', va='bottom', fontweight='bold', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, 'fig1_rmse.png'),
            dpi=150, bbox_inches='tight')

plt.close()
print("Saved fig4_rmse.png")

print("\nAll plots saved. Stats:", stats)

# Save stats for use in report generator
import json
with open(os.path.join(output_dir, 'stats.json'), 'w') as f:
    json.dump(stats, f, indent=2)
