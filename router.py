import heapq

class Router:
    def __init__(self, env):
        self.env = env
        self.reservations = {}

    def heuristic(self, a, b):
        """Manhattan distance heuristic for A* and fast proximity checks."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def a_star_search(self, start, goal):
        """Standard A* pathfinding for a 4-neighbor grid."""
        if start == goal:
            return []
            
        frontier = []
        heapq.heappush(frontier, (0, start))
        came_from = {start: None}
        cost_so_far = {start: 0}
        
        while frontier:
            _, current = heapq.heappop(frontier)
            
            if current == goal:
                break
                
            # 4-neighbor connectivity (Up, Down, Left, Right)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = (current[0] + dx, current[1] + dy)
                
                if self.env.is_navigable(nxt[0], nxt[1]):
                    new_cost = cost_so_far[current] + 1
                    if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                        cost_so_far[nxt] = new_cost
                        priority = new_cost + self.heuristic(goal, nxt)
                        heapq.heappush(frontier, (priority, nxt))
                        came_from[nxt] = current
                        
        # Reconstruct the path
        if goal not in came_from:
            return [] # No path found
            
        path = []
        curr = goal
        while curr != start:
            path.append(curr)
            curr = came_from[curr]
        path.reverse()
        return path

    def assign_tasks_nearest_pickup(self, agents, unassigned_tasks):
        """
        Baseline Method: Da2p.
        Assigns tasks to under-capacity agents based on proximity to pickup.
        """
        assignments_made = 0
        
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue
                
            best_task = None
            min_dist = float('inf')
            
            for task in unassigned_tasks:
                # Using Manhattan distance as a fast proxy for shortest-path distance (spd).
                # The literature assumes precomputed shortest-path distances, 
                # but Manhattan is highly efficient for real-time calculation on our grid.
                dist = self.heuristic(agent.location, task.pickup)
                if dist < min_dist:
                    min_dist = dist
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made
    
    def distance(self, loc1, loc2):
        """Proxy for shortest-path distance (spd) using Manhattan to maintain real-time performance."""
        return abs(loc1[0] - loc2[0]) + abs(loc1[1] - loc2[1])

    def assign_tasks_ht2a(self, agents, unassigned_tasks):
        """
        Hausdorff Distance-Based Method (H_{T2A}).
        Selects the task with the minimum Hausdorff distance score.
        """
        assignments_made = 0
        
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            # Build Agent set A: current loc, unvisited waypoints, and pending deliveries
            A = [agent.location] + agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            min_score = float('inf')

            for task in unassigned_tasks:
                # Task set T: pickup and delivery locations
                T = [task.pickup, task.delivery]
                
                # Calculate H_{T2A} = max_{b in T} min_{a in A} spd(b, a)
                max_dist = -1
                for b in T:
                    # Find nearest point in A to b
                    min_a_dist = min(self.distance(b, a) for a in A)
                    if min_a_dist > max_dist:
                        max_dist = min_a_dist
                        
                # We want to assign the task with the minimum Hausdorff Distance score
                if max_dist < min_score:
                    min_score = max_dist
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made
    

    def simulate_route_cost(self, start_loc, waypoints):
        """
        Simulates the TPMC routing logic (visiting the nearest waypoint iteratively)
        to estimate the total travel cost of a given set of waypoints.
        """
        current_loc = start_loc
        unvisited = list(waypoints)
        total_cost = 0
        
        while unvisited:
            # Find the nearest waypoint from the current hypothetical location
            next_wp = min(unvisited, key=lambda wp: self.distance(current_loc, wp))
            total_cost += self.distance(current_loc, next_wp)
            
            # Move the agent to this waypoint and remove it from the list
            current_loc = next_wp
            unvisited.remove(next_wp)
            
        return total_cost

    def assign_tasks_cb(self, agents, unassigned_tasks):
        """
        Cost-Based Estimation (CB) Method.
        Selects the task that minimizes the agent's total estimated route cost.
        """
        assignments_made = 0
        
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            # The agent's baseline required visits: current unvisited waypoints + pending deliveries
            base_waypoints = agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            min_cost = float('inf')

            for task in unassigned_tasks:
                # Add the candidate task's endpoints to the agent's workload
                hypothetical_waypoints = base_waypoints + [task.pickup, task.delivery]
                
                # Estimate the cost of this new combined route
                cost = self.simulate_route_cost(agent.location, hypothetical_waypoints)
                
                if cost < min_cost:
                    min_cost = cost
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made
    

    def assign_tasks_cpd(self, agents, unassigned_tasks):
        """
        Closeness Centrality-Based Method (C_{pd}).
        Selects the task with the maximum closeness centrality score.
        """
        assignments_made = 0
        
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            # Base nodes: current loc, unvisited waypoints, and pending deliveries
            base_nodes = [agent.location] + agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            max_score = -float('inf')

            for task in unassigned_tasks:
                p = task.pickup
                d = task.delivery
                
                # V_T: The full set of nodes if this task is assigned
                V_T = base_nodes + [p, d]
                
                # Calculate C_p (Centrality of the pickup location)
                sum_dist_p = sum(self.distance(p, x) for x in V_T if x != p)
                C_p = 1.0 / sum_dist_p if sum_dist_p > 0 else 0
                
                # Calculate C_d (Centrality of the delivery location)
                sum_dist_d = sum(self.distance(d, x) for x in V_T if x != d)
                C_d = 1.0 / sum_dist_d if sum_dist_d > 0 else 0
                
                C_pd = C_p + C_d
                
                # We want to MAXIMIZE the centrality score
                if C_pd > max_score:
                    max_score = C_pd
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made
    

    def is_reserved(self, nxt_loc, nxt_time, current_loc, agent_id):
        """Checks for Vertex and Edge (Swapping) collisions at a specific future timestep."""
        # 1. Vertex Collision: Is someone else already planning to be there?
        if self.reservations.get((nxt_loc, nxt_time)) not in (None, agent_id):
            return True
            
        # 2. Edge Collision (Swap): Is an agent moving from 'nxt_loc' to 'current_loc' right now?
        occupant_at_target_now = self.reservations.get((nxt_loc, nxt_time - 1))
        if occupant_at_target_now is not None and occupant_at_target_now != agent_id:
            occupant_at_target_next = self.reservations.get((current_loc, nxt_time))
            if occupant_at_target_now == occupant_at_target_next:
                return True
                
        return False

    def space_time_a_star(self, start_loc, goal_loc, start_time, agent_id):
        """A* that searches through X, Y, and Time, allowing for 'Wait' actions."""
        if start_loc == goal_loc:
            return []

        # Frontier stores: (priority, current_loc, current_time)
        frontier = []
        import heapq
        heapq.heappush(frontier, (0, start_loc, start_time))
        
        # Track where we came from, including time: (loc, time) -> (prev_loc, prev_time)
        came_from = {(start_loc, start_time): None}
        cost_so_far = {(start_loc, start_time): 0}
        
        max_time_depth = start_time + 100  # Prevent infinite loops if completely boxed in

        while frontier:
            _, current, t = heapq.heappop(frontier)
            
            if current == goal_loc:
                # Reconstruct path forwards
                path = []
                curr_state = (current, t)
                while came_from[curr_state] is not None:
                    path.append(curr_state[0])
                    curr_state = came_from[curr_state]
                path.pop()  # Remove start_loc to prevent a 1-timestep synchronization delay
                path.reverse()
                return path
                
            if t >= max_time_depth:
                continue

            # In Space-Time A*, an agent can choose to WAIT in its current cell
            neighbors = [(current[0], current[1])] + [
                (current[0] + dx, current[1] + dy) 
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            ]
            
            nxt_time = t + 1
            for nxt in neighbors:
                if self.env.is_navigable(nxt[0], nxt[1]) and not self.is_reserved(nxt, nxt_time, current, agent_id):
                    new_cost = cost_so_far[(current, t)] + 1
                    if (nxt, nxt_time) not in cost_so_far or new_cost < cost_so_far[(nxt, nxt_time)]:
                        cost_so_far[(nxt, nxt_time)] = new_cost
                        priority = new_cost + self.distance(goal_loc, nxt)
                        heapq.heappush(frontier, (priority, nxt, nxt_time))
                        came_from[(nxt, nxt_time)] = (current, t)

        return []  # No valid path found without collisions