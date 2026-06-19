import heapq

class Router:
    def __init__(self, env):
        self.env = env
        self.reservations = {}

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def distance(self, loc1, loc2):
        return abs(loc1[0] - loc2[0]) + abs(loc1[1] - loc2[1])

    def get_endpoint_traffic(self, agents):
        """Tracks active endpoints to enable load-balancing heuristics."""
        traffic = {}
        for a in agents:
            for task in a.assigned_tasks:
                traffic[task.pickup] = traffic.get(task.pickup, 0) + 1
                traffic[task.delivery] = traffic.get(task.delivery, 0) + 1
            for task in a.active_deliveries:
                traffic[task.delivery] = traffic.get(task.delivery, 0) + 1
        return traffic

    # =====================================================================
    # TASK-CENTRIC FIFO DISPATCHERS (Prevents "Cherry-Picking")
    # =====================================================================

    def assign_tasks_nearest_pickup(self, agents, unassigned_tasks, current_time):
        assignments_made = 0
        endpoint_traffic = self.get_endpoint_traffic(agents)
        
        for task in list(unassigned_tasks):
            free_agents = [a for a in agents if a.can_pickup()]
            if not free_agents: break
                
            best_agent = None
            min_score = float('inf')
            
            for agent in free_agents:
                dist = self.heuristic(agent.location, task.pickup)
                penalty = (endpoint_traffic.get(task.pickup, 0) * 2) + (endpoint_traffic.get(task.delivery, 0) * 2)
                score = dist + penalty
                
                if score < min_score:
                    min_score = score
                    best_agent = agent
                    
            if best_agent:
                best_agent.assign_task(task, self, current_time)
                unassigned_tasks.remove(task)
                endpoint_traffic[task.pickup] = endpoint_traffic.get(task.pickup, 0) + 1
                endpoint_traffic[task.delivery] = endpoint_traffic.get(task.delivery, 0) + 1
                assignments_made += 1
        return assignments_made

    def assign_tasks_ht2a(self, agents, unassigned_tasks, current_time):
        assignments_made = 0
        endpoint_traffic = self.get_endpoint_traffic(agents)
        
        for task in list(unassigned_tasks):
            free_agents = [a for a in agents if a.can_pickup()]
            if not free_agents: break
                
            best_agent = None
            min_score = float('inf')
            
            for agent in free_agents:
                A = [agent.location] + agent.waypoints + [t.delivery for t in agent.active_deliveries]
                T = [task.pickup, task.delivery]
                max_dist = -1
                for b in T:
                    min_a_dist = min(self.distance(b, a) for a in A)
                    if min_a_dist > max_dist:
                        max_dist = min_a_dist
                
                penalty = (endpoint_traffic.get(task.pickup, 0) * 2) + (endpoint_traffic.get(task.delivery, 0) * 2)
                total_score = max_dist + penalty
                
                if total_score < min_score:
                    min_score = total_score
                    best_agent = agent
                    
            if best_agent:
                best_agent.assign_task(task, self, current_time)
                unassigned_tasks.remove(task)
                endpoint_traffic[task.pickup] = endpoint_traffic.get(task.pickup, 0) + 1
                endpoint_traffic[task.delivery] = endpoint_traffic.get(task.delivery, 0) + 1
                assignments_made += 1
        return assignments_made

    # =====================================================================
    # SPACE-TIME A* PATHFINDING & RESERVATIONS
    # =====================================================================

    def is_reserved(self, nxt_loc, nxt_time, current_loc, agent_id):
        # 1. Vertex Collision
        if self.reservations.get((nxt_loc, nxt_time)) not in (None, agent_id):
            return True
        # 2. Edge Collision (Swap)
        occupant_now = self.reservations.get((nxt_loc, nxt_time - 1))
        if occupant_now is not None and occupant_now != agent_id:
            occupant_next = self.reservations.get((current_loc, nxt_time))
            if occupant_now == occupant_next:
                return True
        return False

    def clear_agent_reservations(self, agent_id, current_time):
        keys_to_delete = [k for k, v in self.reservations.items() if v == agent_id and k[1] >= current_time]
        for key in keys_to_delete:
            del self.reservations[key]

    def a_star_search(self, start, goal):
        """Ghost Protocol Fast A*"""
        if start == goal: return []
        frontier = []
        heapq.heappush(frontier, (0, start))
        came_from = {start: None}
        cost_so_far = {start: 0}
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal: break
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nxt = (current[0] + dx, current[1] + dy)
                if self.env.is_navigable(nxt[0], nxt[1]):
                    new_cost = cost_so_far[current] + 1
                    if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                        cost_so_far[nxt] = new_cost
                        priority = new_cost + self.heuristic(goal, nxt)
                        heapq.heappush(frontier, (priority, nxt))
                        came_from[nxt] = current
        if goal not in came_from: return [] 
        path = []
        curr = goal
        while curr != start:
            path.append(curr)
            curr = came_from[curr]
        path.reverse()
        return path

    def space_time_a_star(self, start_loc, goal_loc, start_time, agent_id):
        """True MAPF 3D A* with Temporal Queuing Support."""
        if start_loc == goal_loc:
            return []

        frontier = []
        heapq.heappush(frontier, (0, start_loc, start_time))
        came_from = {(start_loc, start_time): None}
        cost_so_far = {(start_loc, start_time): 0}
        
        # Look far enough ahead to allow queuing at busy stations
        max_time_depth = start_time + 250 

        while frontier:
            _, current, t = heapq.heappop(frontier)
            
            if current == goal_loc:
                path = []
                curr_state = (current, t)
                while came_from[curr_state] is not None:
                    path.append(curr_state[0])
                    curr_state = came_from[curr_state]
                path.reverse()
                return path
                
            if t >= max_time_depth:
                continue

            # (0,0) allows the agent to intentionally "Wait in place" to queue for a spot
            neighbors = [(current[0], current[1])] + [
                (current[0] + dx, current[1] + dy) 
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
            ]
            
            nxt_time = t + 1
            for nxt in neighbors:
                if self.env.is_navigable(nxt[0], nxt[1]) and not self.is_reserved(nxt, nxt_time, current, agent_id):
                    new_cost = cost_so_far[(current, t)] + 1
                    # CRITICAL FIX: Caching uses the 3D (location, time) tuple
                    if (nxt, nxt_time) not in cost_so_far or new_cost < cost_so_far[(nxt, nxt_time)]:
                        cost_so_far[(nxt, nxt_time)] = new_cost
                        priority = new_cost + self.heuristic(goal_loc, nxt)
                        heapq.heappush(frontier, (priority, nxt, nxt_time))
                        came_from[(nxt, nxt_time)] = (current, t)
        return []