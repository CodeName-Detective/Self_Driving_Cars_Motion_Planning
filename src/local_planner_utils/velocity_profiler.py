import numpy as np
from math import sin, cos, pi, sqrt

class VelocityProfiler:
    def __init__(self, time_gap, acceleration_max, slow_speed, stop_line_buffer):
        self._time_gap = time_gap
        self._acceleration_max = acceleration_max
        self._slow_speed = slow_speed
        self._stop_line_buffer = stop_line_buffer
        self._prev_trajectory  = [[0.0, 0.0, 0.0]]
    
    
    def get_open_loop_speed(self, time_step):
        """
        Computes an open loop speed estimate based on the previously planned trajectory
        and the time_step since the last planning cycle.
        
        Given the previous trajectory and a time offset (times_tep), 
        tell me what velocity I would be at if I just replayed that trajectory with no feedback,
        at some given simulation time_step.
        
        At the requested time offset (timestep) along the old trajectory, 
        what velocity was planned? That’s the reference velocity.

        Args:
            time_step (float): time since last planning cycle in seconds

        Returns:
            velocity(float): _description_
        """
        
        # If the trajectory only has one point → just return its velocity.
        if len(self._prev_trajectory) == 1:
            return self._prev_trajectory[0][2]
        
        # If simulation time step is zero or very near to zero, give
        # the start of the trajectory as the, open loop estimate.
        # If the simulation hasn’t advanced in time (time_step < 1e-4) → return the first trajectory velocity.
        if time_step <1e-4:
            return self._prev_trajectory[0][2]
        
        # Walk along the trajectory until you exceed time_step
        # If the time_step is within a segment, interpolate the velocity using reference velocities of two points forming the segment;
        # If it’s longer, move to the next segment and reduce the time_step;
        # If it goes past the whole path, return the last velocity.
        for trajectory_idx in range(len(self._prev_trajectory)-1):
            distance_step = np.linalg.norm(np.subtract(self._prev_trajectory[trajectory_idx+1][0:2], self._prev_trajectory[trajectory_idx][0:2]))
            velocity = self._prev_trajectory[trajectory_idx][2]
            time_delta = distance_step/velocity
            
            # If time_delta exceeds the remaining time in our simulation time_step,
            # interpolate between the velocity of the current step and the velocity
            # of the next step to estimate the open loop velocity.
            # Check if the current segment covers the given timestep
            if time_delta > time_step:
                velocity_current = self._prev_trajectory[trajectory_idx][2]
                velocity_next = self._prev_trajectory[trajectory_idx+1][2]
                velocity_delta = velocity_next-velocity_current
                
                interpolation_ratio = time_step/time_delta
                
                return velocity_current + interpolation_ratio*velocity_delta
            # Otherwise, deduct time took to cover current segment and move to next segment.
            else:
                time_step -= time_delta
        
        # Simulation time step exceeded the length of the path, which means
        # we have likely  stopped. Return the end velocity of the trajectory.
        return self._prev_trajectory[-1][2]
    
    def compute_velocity_profile(self, path, desired_speed, ego_state,
                                 closed_loop_speed, decelerate_to_stop,
                                 lead_car_state, follow_lead_vehicle):
        """
        Computes the velocity profile for the local planner path.
        
        # Takes a path, and computes a velocity profile to our desired speed.
        # - decelerate_to_stop denotes whether or not we need to decelerate to a
        #   stop line
        # - follow_lead_vehicle denotes whether or not we need to follow a lead
        #   vehicle, with state given by lead_car_state.
        # The order of precedence for handling these cases is stop sign handling,
        # lead vehicle handling, then nominal lane maintenance. In a real velocity
        # planner you would need to handle the coupling between these states, but
        # for simplicity this project can be implemented by isolating each case.
        # For all profiles, the required acceleration is given by self._a_max.
        # Recall that the path is of the form [x_points, y_points, t_points].
        
        args:
            path: Path (global frame) that the vehicle will follow.
                Format: [x_points, y_points, t_points]
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith point's y value:
                        paths[1][i]
                It is assumed that the stop line is at the end of the path.
            desired_speed: speed which the vehicle should reach (m/s)
            ego_state: ego state vector for the vehicle, in the global frame.
                format: [ego_x, ego_y, ego_yaw, ego_open_loop_speed]
                    ego_x and ego_y     : position (m)
                    ego_yaw             : top-down orientation [-pi to pi]
                    ego_open_loop_speed : open loop speed (m/s)
            closed_loop_speed: current (closed-loop) speed for vehicle (m/s)
            decelerate_to_stop: Flag where if true, should decelerate to stop
            lead_car_state: the lead vehicle current state.
                Format: [lead_car_x, lead_car_y, lead_car_speed]
                    lead_car_x and lead_car_y   : position (m)
                    lead_car_speed              : lead car speed (m/s)
            follow_lead_vehicle: If true, the ego car should perform lead
                vehicle handling, as the lead vehicle is close enough to
                influence the speed profile of the local path.
        internal parameters of interest:
            self._slow_speed: coasting speed (m/s) of the vehicle before it 
                comes to a stop
            self._stop_line_buffer: buffer distance to stop line (m) for vehicle
                to stop at
            self._a_max: maximum acceleration/deceleration of the vehicle (m/s^2)
            self._time_gap: Amount of time taken to reach the lead vehicle from
                the current position
        returns:
            profile: Updated profile which contains the local path as well as
                the speed to be tracked by the controller (global frame).
                Length and speed in m and m/s.
                Format: [[x0, y0, v0],
                         [x1, y1, v1],
                         ...,
                         [xm, ym, vm]]
                example:
                    profile[2][1]: 
                    returns the 3rd point's y position in the local path

                    profile[5]:
                    returns [x5, y5, v5] (6th point in the local path)
        """
        profile = []
        
        # For our profile generate get initial seed from ego vehicle status,
        # use the open loop speed as our initial speed.
        start_speed = ego_state[3]
        
        if decelerate_to_stop:
            # Generate a trapezoidal profile to decelerate to stop.
            profile = self.decelerate_to_stop_velocity_profile(path, start_speed)
        elif follow_lead_vehicle:
            # If we need to follow the lead vehicle, make sure we decelerate to its
            # speed by the time we reach the time gap point.
            profile = self.follow_lead_vehicle_velocity_profile(path, start_speed, desired_speed, lead_car_state)
        else:
            # Otherwise, compute the profile to reach our desired speed.
            profile = self.nominal_lane_maintenance_velocity_profile(path, start_speed, desired_speed)
        
        # Interpolate between the zeroth state and the first state.
        # This prevents the myopic controller from getting stuck at the zeroth
        # state.
        # We compute interpolated_state to avoid the controller locking onto the current state and not moving.
        # It ensures the controller always sees a reference slightly ahead(10%) and keeps progressing.
        # The very first reference point is slightly ahead in both position and velocity.
        # So the controller always has a small “pull forward” target instead of sitting still.
        # Controller calculates position error and velocity error. If both reference and current are same error will be zero and will not move forward.
        if len(profile) > 1:
            interpolated_start_state = []
            # X-coordinate
            interpolated_start_state.append(profile[0][0] + 0.1 * (profile[1][0] - profile[0][0]))
            # Y-coordinate
            interpolated_start_state.append(profile[0][1] + 0.1 * (profile[1][1] - profile[0][1]))
            #Velocity
            interpolated_start_state.append(profile[0][2] + 0.1 * (profile[1][2] - profile[0][2]))
            
            # Adding to new start state
            del profile[0]
            profile.insert(0, interpolated_start_state)
        
        # Save the planned profile for open loop speed estimation.
        self._prev_trajectory = profile
        return profile
    @staticmethod
    def calculate_distance(velocity_initial, velocity_final, acceleration):
        """Computes the distance given an initial and final speed, with a constant
        acceleration.
        
        # Using d = (v_f^2 - v_i^2) / (2 * a), compute the distance
        # required for a given acceleration/deceleration.
        
        args:
            velocity_initial: initial speed (m/s)
            velocity_final: final speed (m/s)
            acceleration: acceleration (m/s^2)
        returns:
            distance: the final distance(m) need to travel for to reach velocity_final,
                        with acceleration from velocity_initial
        """
        distance = (velocity_final**2 - velocity_initial**2)/(2*acceleration)
        return distance
    @staticmethod
    def calculate_final_speed(velocity_initial, acceleration, distance):
        """Computes the final speed given an initial speed, distance traveled,
        and a constant acceleration.
        
        # Using v_f = sqrt(v_i^2 + 2ad), compute the final speed for a given
        # acceleration across a given distance, with initial speed v_i.
        # Make sure to check the discriminant of the radical. If it is negative,
        # return zero as the final speed.
        
        args:
            velocity_initial: initial speed (m/s)
            acceleration: acceleration (m/s^2)
            distance: distance to be traveled (m)
        returns:
            velocity_final: the final speed (m/s)
        """
        velocity_final_sq = velocity_initial**2 + 2*acceleration*distance
        if velocity_final_sq < 0:
            velocity_final = 0
        else:
            velocity_final = sqrt(velocity_final_sq)
        return velocity_final
    
    def decelerate_to_stop_velocity_profile(self, path, start_speed):
        """Computes the velocity profile for the local path to decelerate to a
        stop.
        
        args:
            path: Path (global frame) that the vehicle will follow.
                Format: [x_points, y_points, t_points]
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith point's y value:
                        paths[1][i]
                It is assumed that the stop line is at the end of the path.
            start_speed: speed which the vehicle starts with (m/s)
        internal parameters of interest:
            self._slow_speed: coasting speed (m/s) of the vehicle before it 
                comes to a stop
            self._stop_line_buffer: buffer distance to stop line (m) for vehicle
                to stop at
            self._a_max: maximum acceleration/deceleration of the vehicle (m/s^2)
        returns:
            profile: deceleration profile which contains the local path as well
                as the speed to be tracked by the controller (global frame).
                Length and speed in m and m/s.
                Format: [[x0, y0, v0],
                         [x1, y1, v1],
                         ...,
                         [xm, ym, vm]]
                example:
                    profile[2][1]: 
                    returns the 3rd point's y position in the local path

                    profile[5]:
                    returns [x5, y5, v5] (6th point in the local path)
        """
        profile = []
        slow_speed = self._slow_speed
        stop_line_buffer = self._stop_line_buffer
        
        # decel_distance goes from start_speed to some coasting speed (slow_speed),
        # then brake_distance goes from slow_speed to 0,
        # both at a constant deceleration.
        decelerate_distance = VelocityProfiler.calculate_distance(start_speed, slow_speed, -self._acceleration_max)
        brake_distance = VelocityProfiler.calculate_distance(slow_speed, 0, -self._acceleration_max)
        
        # Compute Total Path Length
        total_path_length = 0.0
        for path_point_idx in range(len(path[0])-1):
            total_path_length += np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx], path[1][path_point_idx+1] - path[1][path_point_idx]])
        
        # Compute the index at which we should stop. Happens before stop line buffer
        #Starting at end of the path and go back till we reach stop_line_buffer_distance
        stop_index = len(path[0]) - 1
        distance_tracker = 0.0
        while (stop_index > 0) and (distance_tracker < stop_line_buffer):
            #Distance between line_segment stop_index and stop_index-1
            distance_tracker += np.linalg.norm([path[0][stop_index] - path[0][stop_index-1], path[1][stop_index] - path[1][stop_index-1]])
            stop_index -= 1
        
        if brake_distance+decelerate_distance+stop_line_buffer > total_path_length:
            # If the brake_distance+decelerate_distance+stop_line_buffer exceeds 
            # the length of the path, then we cannot
            # perform a smooth deceleration and require a harder deceleration. Build
            # the path up in reverse to ensure we reach zero speed at the required
            # time.
            speeds = []
            velocity_final = 0.0
            
            # The speeds past the stop line buffer should be zero.
            # Hence we go from stop_index to end of the path
            for path_point_idx in range(stop_index, len(path[0])):
                speeds.insert(0, 0,0)
            
            # The rest of the speeds should be a linear ramp from zero,
            # decelerating at -self._a_max.
            for path_point_idx in reversed(range(stop_index)):
                distance = np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx],path[1][path_point_idx+1] - path[1][path_point_idx]])
                velocity_initial = VelocityProfiler.calculate_final_speed(velocity_final, self._acceleration_max, distance)
                
                # We don't want to have points above the starting speed
                # along our profile, so clamp to start_speed.
                if velocity_initial > start_speed:
                    velocity_initial = start_speed
                
                speeds.insert(0, velocity_initial)
                velocity_final = velocity_initial
            
            for path_point_idx in range(len(speeds)):
                profile.append([path[0][path_point_idx], path[1][path_point_idx], speeds[path_point_idx]])
        else:
            
             # Compute the index at which to start braking down to zero.
            brake_index = stop_index
            distance_tracker = 0.0
            while (brake_distance >0) and (distance_tracker < brake_distance):
                distance_tracker += np.linalg.norm([path[0][brake_index] - path[0][brake_index-1],path[1][brake_index] - path[1][brake_index-1]])
                brake_index -= 1
            
            # Compute the index to stop decelerating to the slow speed.  This is
            # done by stepping through the points until accumulating
            # decel_distance of distance to said index, starting from the the
            # start of the path.
            decelerate_index = 0
            distance_tracker = 0.0
            while (decelerate_index < brake_index) and (distance_tracker < decelerate_distance):
                distance_tracker += np.linalg.norm([path[0][decelerate_index+1] - path[0][decelerate_index], path[1][decelerate_index+1] - path[1][decelerate_index]])
                decelerate_index -= 1
            
            # The speeds from the start to decelerate_index should be a linear ramp
            # from the current speed down to the slow_speed, decelerating at
            # -self._acceleration_max.
            velocity_initial = start_speed
            for path_point_idx in range(decelerate_distance):
                distance = np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx],path[1][path_point_idx+1] - path[1][path_point_idx]])
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, -self._acceleration_max, distance)
                # We don't want to overshoot our slow_speed, so clamp it to that.
                if velocity_final < slow_speed:
                    velocity_final = slow_speed
                profile.append([path[0][path_point_idx], path[1][path_point_idx], velocity_final])
                velocity_initial = velocity_final
            
            # In this portion of the profile, we are maintaining our slow_speed.
            for path_point_idx in range(decelerate_index, brake_index):
                profile.append([path[0][path_point_idx], path[1][path_point_idx], velocity_initial])
            
            # The speeds from the brake_index to stop_index should be a
            # linear ramp from the slow_speed down to the 0, decelerating at
            # -self._acceleration_max.
            for path_point_idx in range(brake_distance, stop_index):
                distance = np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx],path[1][path_point_idx+1] - path[1][path_point_idx]])
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, -self._acceleration_max, distance)
                profile.append([path[0][path_point_idx], path[1][path_point_idx], velocity_final])
                velocity_initial = velocity_final
            
            # The rest of the profile consists of our stop_line_buffer, so
            # it contains zero speed for all points.
            for path_point_idx in range(stop_index, len(path[0])):
                profile.append([path[0][path_point_idx], path[1][path_point_idx], 0.0])
        
        return profile
    
    def follow_lead_vehicle_velocity_profile(self,path, start_speed, desired_speed, lead_car_state):
        """
        Computes the velocity profile for following a lead vehicle.
        
        args:
            path: Path (global frame) that the vehicle will follow.
                Format: [x_points, y_points, t_points]
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith point's y value:
                        paths[1][i]
                It is assumed that the stop line is at the end of the path.
            start_speed: speed which the vehicle starts with (m/s)
            desired_speed: speed which the vehicle should reach (m/s)
            lead_car_state: the lead vehicle current state.
                Format: [lead_car_x, lead_car_y, lead_car_speed]
                    lead_car_x and lead_car_y   : position (m)
                    lead_car_speed              : lead car speed (m/s)
        internal parameters of interest:
            self._a_max: maximum acceleration/deceleration of the vehicle (m/s^2)
            self._time_gap: Amount of time taken to reach the lead vehicle from
                the current position
        returns:
            profile: Updated follow vehicle profile which contains the local
                path as well as the speed to be tracked by the controller 
                (global frame).
                Length and speed in m and m/s.
                Format: [[x0, y0, v0],
                         [x1, y1, v1],
                         ...,
                         [xm, ym, vm]]
                example:
                    profile[2][1]: 
                    returns the 3rd point's y position in the local path

                    profile[5]:
                    returns [x5, y5, v5] (6th point in the local path)
        """
        profile = []
        
        # Find the closest point to the lead vehicle on our planned path.
        min_index = len(path[0])-1
        min_distance = float('Inf')
        for path_point_idx in range(len(path)):
            distance = np.linalg.norm([path[0][path_point_idx] - lead_car_state[0], path[1][path_point_idx] - lead_car_state[1]])
            
            if distance < min_distance:
                min_distance = distance
                min_index = path_point_idx
        
        # Compute the time gap point, assuming our velocity is held constant at
        # the minimum of the desired speed and the ego vehicle's velocity, from
        # the closest point to the lead vehicle on our planned path.
        # computing the point on the trajectory where the ego vehicle must be to satisfy the time gap following distance.
        desired_speed = min(lead_car_state[2], desired_speed)
        ramp_end_index = min_index
        distance = min_distance
        distance_gap = desired_speed * self._time_gap # self._time_gap decides how much time gap we need to maintain.
        while (ramp_end_index>0) and (distance > distance_gap):
            distance += np.linalg.norm([path[0][ramp_end_index] - path[0][ramp_end_index-1], path[1][ramp_end_index] - path[1][ramp_end_index-1]])
            ramp_end_index -= 1
        
        # We now need to reach the ego vehicle's speed by the time we reach the
        # time gap point, ramp_end_index, which therefore is the end of our ramp
        # velocity profile.
        if desired_speed<start_speed:
            # TO Ramp down
            decelerate_distance = VelocityProfiler.calculate_distance(start_speed, desired_speed, -self._acceleration_max)
        else:
            # TO ramp up
            decelerate_distance = VelocityProfiler.calculate_distance(start_speed, desired_speed, self._acceleration_max)
        
        # Here we will compute the speed profile from our initial speed to the
        # end of the ramp.
        velocity_initial = start_speed
        for path_point_idx in range(ramp_end_index+1):
            distance = np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx], path[1][path_point_idx+1] - path[1][path_point_idx]])
            
            if desired_speed < start_speed:
                # Ramp down
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, -self._acceleration_max, distance)
            else:
                # Ramp Up
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, self._acceleration_max, distance)
            profile.append([path[0][path_point_idx], path[1][path_point_idx], velocity_initial])
            velocity_initial = velocity_final
        
        # Once we hit the time gap point, we need to be at the desired speed.
        # If we can't get there using a_max, do an abrupt change in the profile
        # to use the controller to decelerate more quickly.
        for path_point_idx in range(ramp_end_index + 1, len(path[0])):
            profile.append([path[0][path_point_idx], path[1][path_point_idx], desired_speed])
        
        return profile
    
    def nominal_lane_maintenance_velocity_profile(self, path, start_speed, desired_speed):
        """
        Computes the velocity profile for the local planner path in a normal
        speed tracking case.
        
        args:
            path: Path (global frame) that the vehicle will follow.
                Format: [x_points, y_points, t_points]
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith point's y value:
                        paths[1][i]
                It is assumed that the stop line is at the end of the path.
            desired_speed: speed which the vehicle should reach (m/s)
        internal parameters of interest:
            self._a_max: maximum acceleration/deceleration of the vehicle (m/s^2)
        returns:
            profile: Updated nominal speed profile which contains the local path
                as well as the speed to be tracked by the controller (global frame).
                Length and speed in m and m/s.
                Format: [[x0, y0, v0],
                         [x1, y1, v1],
                         ...,
                         [xm, ym, vm]]
                example:
                    profile[2][1]: 
                    returns the 3rd point's y position in the local path

                    profile[5]:
                    returns [x5, y5, v5] (6th point in the local path)
        """
        profile = []
        
        # Compute distance traveled from start speed to desired speed using
        # a constant acceleration.
        if desired_speed < start_speed:
            # TO Ramp down
            accelerate_distance = VelocityProfiler.calculate_distance(start_speed, desired_speed, -self._acceleration_max)
        else:
            # To Ramp Up
            accelerate_distance = VelocityProfiler.calculate_distance(start_speed, desired_speed, self._acceleration_max)
        
        # Here we will compute the end of the ramp for our velocity profile.
        # At the end of the ramp, we will maintain our final speed.
        ramp_end_index = 0
        distance_tracker = 0.0
        while (ramp_end_index < len(path[0])-1) and (distance_tracker < accelerate_distance):
            distance_tracker += np.linalg.norm([path[0][ramp_end_index+1] - path[0][ramp_end_index], path[1][ramp_end_index+1] - path[1][ramp_end_index]])
            ramp_end_index += 1
        
        # Here we will actually compute the velocities along the ramp.
        velocity_initial = start_speed
        for path_point_idx in range(ramp_end_index):
            distance = np.linalg.norm([path[0][path_point_idx+1] - path[0][path_point_idx], path[1][path_point_idx+1] - path[1][path_point_idx]])
            
            if desired_speed < start_speed:
                # Ramp Down
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, -self._acceleration_max, distance)
                if velocity_final < desired_speed:
                    velocity_final = desired_speed
            else:
                # Ramp Up
                velocity_final = VelocityProfiler.calculate_final_speed(velocity_initial, self._acceleration_max, distance)
                if velocity_final > desired_speed:
                    velocity_final = desired_speed
            
            profile.append([path[0][path_point_idx], path[1][path_point_idx], velocity_initial])
            velocity_initial = velocity_final
        
        # If the ramp is over, then for the rest of the profile we should
        # track the desired speed.
        for path_point_idx in range(ramp_end_index+1, len(path[0])):
            profile.append([path[0][path_point_idx], path[1][path_point_idx], desired_speed])
        
        return profile