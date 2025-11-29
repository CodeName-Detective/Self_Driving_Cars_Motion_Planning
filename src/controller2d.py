import cutils
import numpy as np

class Controller2D(object):
    def __init__(self, waypoints):
        self.vars = cutils.CUtils()
        self._lookahead_distance = 2.0
        
        # Current State Variables
        self._current_x = 0
        self._current_y = 0
        self._current_yaw = 0
        self._current_speed = 0
        
        self._desire_speed = 0
        
        # Input Frame details
        self._current_frame = 0
        self._current_timestamp = 0
        
        self._start_control_loop    = False
        
        # Control Input Parameters
        self._set_throttle          = 0
        self._set_brake             = 0
        self._set_steer             = 0
        
        self._waypoints             = waypoints
        
        # Some Constants
        self._conv_rad_to_steer     = 180.0 / 70.0 / np.pi
        self._pi                    = np.pi
        self._2pi                   = 2.0 * np.pi
    
    
    def update_values(self, x, y, yaw, speed, time_stamp, frame):
        self._current_x         = x
        self._current_y         = y
        self._current_yaw       = yaw
        self._current_speed     = speed
        self._current_timestamp = time_stamp
        self._current_frame     = frame
        
        if self._current_frame:
            self._start_control_loop = True
    
    
    def get_lookahead_index(self, lookahead_distance):
        min_idx = 0
        min_dist = float('Inf')
        for waypoint_idx in range(len(self._waypoints)):
            dx = self._waypoints[waypoint_idx][0] - self._current_x
            dy = self._waypoints[waypoint_idx][1] - self._current_y
            dist = np.linalg.norm(np.array([dx, dy]))
            
            if dist < min_dist:
                min_dist = dist
                min_idx = waypoint_idx
        
        total_dist = min_dist
        lookahead_idx = min_idx
        
        for waypoint_idx in range(min_idx+1, len(self._waypoints)):
            if total_dist >= lookahead_distance:
                break
            
            dx = self._waypoints[waypoint_idx][0] - self._waypoints[waypoint_idx-1][0]
            dy = self._waypoints[waypoint_idx][1] - self._waypoints[waypoint_idx-1][1]
            total_dist += np.linalg.norm(np.array([dx, dy]))
            lookahead_idx = waypoint_idx
        
        return lookahead_idx
    
    
    def update_desired_speed(self):
        min_idx = 0
        min_dist = float('inf')
        for waypoint_idx in range(len(self._waypoints)):
            dx = self._waypoints[waypoint_idx][0] - self._current_x
            dy = self._waypoints[waypoint_idx][1] - self._current_y
            dist = np.linalg.norm(np.array([dx, dy]))
            
            if dist < min_dist:
                min_dist = dist
                min_idx = waypoint_idx
        
        self._desired_speed = self._waypoints[min_idx][2]
    
    
    def update_waypoints(self, new_waypoints):
        self._waypoints = new_waypoints
    
    def get_commands(self):
        return self._set_throttle, self._set_steer, self._set_brake
    
    def set_throttle(self, input_throttle):
        # Clamp the throttle command to valid bounds
        throttle = np.fmax(np.fmin(input_throttle, 1.0),0.0)
        self._set_throttle = throttle
    
    def set_steer(self, input_steer_in_rad):
        # Covnert radians to [-1, 1]
        input_steer = self._conv_rad_to_steer * input_steer_in_rad
        
        # Clamp the steering command to valid bounds
        steer           = np.fmax(np.fmin(input_steer, 1.0), -1.0)
        self._set_steer = steer
    
    def set_brake(self, input_brake):
        # Clamp the steering command to valid bounds
        brake           = np.fmax(np.fmin(input_brake, 1.0), 0.0)
        self._set_brake = brake
    
    def update_controls(self):
        ######################################################
        # RETRIEVE SIMULATOR FEEDBACK
        ######################################################
        x               = self._current_x
        y               = self._current_y
        yaw             = self._current_yaw
        vel             = self._current_speed
        self.update_desired_speed()
        vel_desired     = self._desired_speed
        time_stamp      = self._current_timestamp
        waypoints       = self._waypoints
        throttle_output = 0
        steer_output    = 0
        brake_output    = 0

        self.vars.create_var('kp', 0.50)
        self.vars.create_var('ki', 0.30)
        self.vars.create_var('integrator_min', 0.0)
        self.vars.create_var('integrator_max', 10.0)
        self.vars.create_var('kd', 0.13)
        self.vars.create_var('kp_heading', 8.00)
        self.vars.create_var('k_speed_crosstrack', 0.00)
        self.vars.create_var('cross_track_deadband', 0.01)
        self.vars.create_var('x_prev', 0.0)
        self.vars.create_var('y_prev', 0.0)
        self.vars.create_var('yaw_prev', 0.0)
        self.vars.create_var('vel_prev', 0.0)
        self.vars.create_var('time_stamp_prev', 0.0)
        self.vars.create_var('vel_error', 0.0)
        self.vars.create_var('vel_error_prev', 0.0)
        self.vars.create_var('vel_error_integral', 0.0)
        
        if self._start_control_loop:
            
            # Longitudinal Control
            self.vars.vel_error = vel_desired - vel
            
            ## CumVel_error * dt
            self.vars.vel_error_integral += self.vars.vel_error * (time_stamp - self.vars.time_stamp_prev)
            
            ## dv_error/dt
            vel_error_rate_of_change = (self.vars.vel_error - self.vars.vel_error_prev)/(time_stamp - self.vars.time_stamp_prev)
            
            ## cap the integrator sum to a min/max
            self.vars.v_error_integral = np.fmax(np.fmin(self.vars.vel_error_integral, self.vars.integrator_max), self.vars.integrator_min)
            
            throttle_output = (self.vars.kp * self.vars.vel_error) + (self.vars.ki * self.vars.vel_error_integral) + (self.vars.kd * vel_error_rate_of_change)
            
            # Lateral Control
            ## Find cross track error (assume point with closest distance)
            crosstrack_error = float('inf')
            crosstrack_vector = np.array([float('inf'), float('inf')])
            
            look_ahead_index = self.get_lookahead_index(self._lookahead_distance)
            crosstrack_vector = np.array([
                waypoints[look_ahead_index][0]-x-self._lookahead_distance*np.cos(yaw),
                waypoints[look_ahead_index][1]-y-self._lookahead_distance*np.sin(yaw)
            ])
            crosstrack_error = np.linalg.norm(crosstrack_error)
            
            # Set deadband to reduce oscillations
            if crosstrack_error < self.vars.cross_track_deadband:
                crosstrack_error = 0.0
            
            # Compute the sign of the crosstrack error
            crosstrack_heading = np.arctan2(crosstrack_vector[1], crosstrack_vector[0])
            crosstrack_heading_error = crosstrack_heading - yaw
            ## Angle wrapping from -pi to pi
            crosstrack_heading_error = ((crosstrack_heading_error + self._pi) % self._2pi) - self._pi
            crosstrack_sign = np.sign(crosstrack_heading_error)
            
            # Compute heading relative to trajectory(heading error)
            ## First ensure we are not in the last index, If we are
            ## flip back to the first index
            if look_ahead_index < len(waypoints)-1:
                vector_wp0_to_wp1 = np.array([
                    waypoints[look_ahead_index+1][0] - waypoints[look_ahead_index][0],
                    waypoints[look_ahead_index+1][1] - waypoints[look_ahead_index][1]
                ])
            else:
                vector_wp0_to_wp1 = np.array([
                    waypoints[0][0] - waypoints[-1][0],
                    waypoints[0][1] - waypoints[-1][1]
                ])
            
            trajectory_heading = np.arctan2(vector_wp0_to_wp1[1], vector_wp0_to_wp1[0])
            
            heading_error = trajectory_heading - yaw
            ## Angle wrapping from -pi to pi
            heading_error = ((heading_error + self._pi) % self._2pi) - self._pi
            
            # Compute steering command based on error
            steer_output = heading_error + np.arctan(crosstrack_sign * crosstrack_error * self.vars.kp_heading / (vel + self.vars.k_speed_crosstrack))
            
            # Set Controls Output
            self.set_throttle(throttle_output) # in percent (0 to 1)
            self.set_steer(steer_output) # in rad (-1.22 to 1.22)
            self.set_brake(brake_output) # in percent (0 to 1)
        
        self.vars.x_prev          = x
        self.vars.y_prev          = y
        self.vars.yaw_prev        = yaw
        self.vars.vel_prev        = vel
        self.vars.vel_error_prev  = self.vars.vel_error
        self.vars.time_stamp_prev = time_stamp