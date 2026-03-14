Extended Kalman Filter for Vehicle Localization
 Author: Rohit Reddy Udumula 
 Overview
 Vehicle localization is a fundamental problem in autonomous systems. This project implements an Extended Kalman Filter (EKF) in Python to estimate vehicle position, heading, and velocity by fusing multiple sensor measurements. The EKF handles the inherently nonlinear nature of vehicle motion, which makes standard linear Kalman Filters insufficient.
 
 The following sensors are fused in this algorithm:
 
 Inertial Measurement Unit (IMU): Provides high-rate acceleration and angular velocity measurements.
 Wheel Odometry: Provides longitudinal speed and yaw rate from wheel encoders.
 GNSS Receiver: Supplies absolute position fixes at a low frequency (1 Hz) to bound the integrative drift of the IMU.
 
 System Model FormulationThe nonlinear state-space model tracks five variables:
 
 x=\begin{bmatrix}p_x\\p_y\\\psi\v_x\v_y\end{bmatrix}$$Where:$p_x$, $p_y$ = global position (meters) 
 $\psi$ = heading angle (rad)
  $v_x$, $v_y$ = body-frame velocities (m/s) 
  
  Because the state transition is nonlinear, the algorithm linearizes it at each time step by evaluating a $5 \times 5$ Jacobian matrix.
  
  Performance and Results
  
  The EKF successfully fuses IMU, wheel odometry, and GNSS measurements to maintain bounded error under nonlinear motion, including turns and curved segments.
  
  Position Error Statistics:
  
  Method               Mean Error(m)   Max Error(m)  RMSE(m)
  Dead Reckoning.        19.767          36.750      24.062 
  GNSS (Raw)              3.460           7.430       3.929 
  EKF Fusion              1.660           4.664       1.913 
  
  The EKF fusion achieved a 12x reduction in position RMSE compared to pure dead reckoning.
  
  Project Structure
  The main simulation loop runs at 10 Hz. Each iteration predicts the state using the IMU, corrects it with the wheel odometer, and conditionally corrects with GNSS when a new fix is available.
  
  kalman_vehicle.py: The main Python implementation containing the simulation parameters, ground-truth trajectory generation, sensor simulation, and the VehicleEKF class.
  
  plots/: Generated visualizations of trajectory comparisons, position/heading errors, and sensor fusion estimates.
  
  output/: Contains stats.json for exported summary statistics.
  
  Installation and Execution
  This implementation uses numerical computing and plotting libraries numpy and matplotlib.
  1.Clone the repository.
  2.Run the main simulation script: python kalman_vehicle.py