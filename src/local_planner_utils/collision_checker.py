import numpy as np
from scipy import spatial
from math import sin, cos, pi, sqrt

class CollisionChecker:
    def __init__(self, circle_offsets, circle_radii, weight):
        self._circle_offsets = circle_offsets
        self._circle_radii = circle_radii
        self._weight = weight
    
    def collision_check(self, paths, obstacles):
        """
        Returns a bool array on whether each path is collision free.
        
        Takes in a set of paths and obstacles, and returns an array
        of bools that says whether or not each path is collision free

        args:
            paths: A list of paths in the global frame.
                A path is a list of points of the following format:
                    [x_points, y_points, t_points]:
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith path, jth point's t value:
                        paths[i][2][j]
            obstacles: A list of [x, y] points that represent points along the
                border of obstacles, in the global frame.
                Format: [[x0, y0],
                         [x1, y1],
                         ...,
                         [xn, yn]]
                , where n is the number of obstacle points and units are [m, m]

        returns:
            collision_check_array: A list of boolean values which classifies
                whether the path is collision-free (true), or not (false). The
                ith index in the collision_check_array list corresponds to the
                ith path in the paths list.
        """
        collision_check_array = np.zeros(len(paths), dtype=bool)
        
        for path_idx in range(len(paths)):
            collision_free = True
            current_path = paths[path_idx]
            
            for path_point_idx in range(len(paths[path_idx])):
                
                # Calculate Circle Locations(Centers) at each point across each path
                # The circle offsets need to placed at each point along the path,
                # with the offset rotated by the yaw of the vehicle.
                # Each path is of the form [[x_values], [y_values],
                # [theta_values]], where each of x_values, y_values, and
                # theta_values are in sequential order.

                # Thus, we need to compute:
                # circle_x = point_x + circle_offset*cos(yaw)
                # circle_y = point_y circle_offset*sin(yaw)
                # for each point along the path.

                circle_locations = np.zeros((len(self._circle_offsets), 2))

                circle_offsets_x = []
                circle_offsets_y = []
                for circle_offset in self._circle_offsets:
                    circle_offsets_x.append(circle_offset * int(cos(current_path[2][path_point_idx])))
                    circle_offsets_y.append(circle_offset * int(sin(current_path[2][path_point_idx])))
                
                circle_locations[:,0] = current_path[0][path_point_idx] + circle_offsets_x
                circle_offsets_y[:,1] = current_path[1][path_point_idx] + circle_offsets_y
                
                # Check if any of the circles across the path collides with obstacles
                for obstacle_idx in range(len(obstacles)):
                    distance_obstacle_to_circle_center = spatial.distance.cdist(obstacles[obstacle_idx], circle_locations)
                    collision_distance = np.subtract(distance_obstacle_to_circle_center, self._circle_radii)
                    collision_free = collision_free and (not np.any(collision_distance<0))
                    
                    if not collision_free:
                        break
                if not collision_free:
                    break
            
            collision_check_array[path_idx] = collision_free
        
        return collision_check_array
    
    def select_best_path_index(self, paths, collision_check_array, goal_state):
        """
        Returns the path index which is best suited for the vehicle to
        traverse.

        Selects a path index which is closest to the center line as well as far
        away from collision paths.

        args:
            paths: A list of paths in the global frame.
                A path is a list of points of the following format:
                    [x_points, y_points, t_points]:
                        x_points: List of x values (m)
                        y_points: List of y values (m)
                        t_points: List of yaw values (rad)
                    Example of accessing the ith path, jth point's t value:
                        paths[i][2][j]
            collision_check_array: A list of boolean values which classifies
                whether the path is collision-free (true), or not (false). The
                ith index in the collision_check_array list corresponds to the
                ith path in the paths list.
            goal_state: Goal state for the vehicle to reach (centerline goal).
                format: [x_goal, y_goal, v_goal], unit: [m, m, m/s]
        useful variables:
            self._weight: Weight that is multiplied to the best index score.
        returns:
            best_index: The path index which is best suited for the vehicle to
                navigate with.
        """
        best_path_idx = None
        best_score = float('Inf')
        
        for path_idx in range(len(paths)):
            if collision_check_array[path_idx]:
                current_path = paths[path_idx]
                
                # Distance between goal state and last point of the path act as score
                # Closer the distance, better the path
                score = sqrt((goal_state[0]-current_path[0][-1])**2 + (goal_state[1]-current_path[1][-1])**2)
                
                # Compute the "proximity to other colliding paths" score
                # More the distance from other paths, better the path
                # Checking distance between last points of the paths
                for another_path_idx in range(len(paths)):
                    # Selecting only paths that don't have any collision and remove current path
                    if path_idx != another_path_idx and (not collision_check_array[another_path_idx]):
                        another_path = paths[another_path_idx]
                        distance = sqrt((another_path[0][-1]-current_path[0][-1])**2 + (another_path[1][-1]-current_path[1][-1])**2)
                        
                        #score += self._weight * -distance
                        score += self._weight /(distance+10e-5)
            else:
                score = float('Inf')
            
            if score < best_score:
                best_score = score
                best_path_idx = path_idx
        
        return best_path_idx