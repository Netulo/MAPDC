import heapq

class Router:
    def __init__(self, env):
        self.env = env
        self.reservations = {}

    def distance(self, loc1, loc2):
        """Manhattan distance"""
        return abs(loc1[0] - loc2[0]) + abs(loc1[1] - loc2[1])

    def assign_tasks_nearest_pickup(self, agents, unassigned_tasks, current_time):
        """
        D_{a2p}
        """
        assignments_made = 0
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue
                
            best_task = None
            min_dist = float('inf')
            
            for task in unassigned_tasks:
                dist = self.distance(agent.location, task.pickup)
                if dist < min_dist:
                    min_dist = dist
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made

    def assign_tasks_ht2a(self, agents, unassigned_tasks, current_time):
        """
        Hausdorff Distance-Based Method (H_{T2A})
        """
        assignments_made = 0
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            A = [agent.location] + agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            min_score = float('inf')

            for task in unassigned_tasks:
                T = [task.pickup, task.delivery]
                
                max_dist = -1
                for b in T:
                    min_a_dist = min(self.distance(b, a) for a in A)
                    if min_a_dist > max_dist:
                        max_dist = min_a_dist
                        
                if max_dist < min_score:
                    min_score = max_dist
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made

    def simulate_route_cost(self, start_loc, waypoints):
        current_loc = start_loc
        unvisited = list(waypoints)
        total_cost = 0
        
        while unvisited:
            next_wp = min(unvisited, key=lambda wp: self.distance(current_loc, wp))
            total_cost += self.distance(current_loc, next_wp)
            current_loc = next_wp
            unvisited.remove(next_wp)
            
        return total_cost

    def assign_tasks_cb(self, agents, unassigned_tasks, current_time):
        """
        Cost-Based Estimation (CB)
        """
        assignments_made = 0
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            base_waypoints = agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            min_cost = float('inf')

            for task in unassigned_tasks:
                hypothetical_waypoints = base_waypoints + [task.pickup, task.delivery]
                
                cost = self.simulate_route_cost(agent.location, hypothetical_waypoints)
                
                if cost < min_cost:
                    min_cost = cost
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made

    def assign_tasks_cpd(self, agents, unassigned_tasks, current_time):
        """
        Closeness Centrality-Based Method (C_{pd})
        """
        assignments_made = 0
        for agent in agents:
            if not agent.can_pickup() or not unassigned_tasks:
                continue

            base_nodes = [agent.location] + agent.waypoints + [t.delivery for t in agent.active_deliveries]
            
            best_task = None
            max_score = -float('inf')

            for task in unassigned_tasks:
                p = task.pickup
                d = task.delivery
                
                V_T = base_nodes + [p, d]
                
                sum_dist_p = sum(self.distance(p, x) for x in V_T if x != p)
                C_p = 1.0 / sum_dist_p if sum_dist_p > 0 else 0
                
                sum_dist_d = sum(self.distance(d, x) for x in V_T if x != d)
                C_d = 1.0 / sum_dist_d if sum_dist_d > 0 else 0
                
                C_pd = C_p + C_d
                
                if C_pd > max_score:
                    max_score = C_pd
                    best_task = task
                    
            if best_task:
                agent.assign_task(best_task)
                unassigned_tasks.remove(best_task)
                assignments_made += 1
                
        return assignments_made

    def is_reserved(self, nxt_loc, nxt_time, current_loc, agent_id):
        if self.reservations.get((nxt_loc, nxt_time)) not in (None, agent_id):
            return True
            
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
        """A*"""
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
                        priority = new_cost + self.distance(goal, nxt)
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
        if start_loc == goal_loc:
            return []

        frontier = []
        import heapq
        heapq.heappush(frontier, (0, start_loc, start_time))
        
        came_from = {(start_loc, start_time): None}
        cost_so_far = {(start_loc, start_time): 0}
        
        max_time_depth = start_time + 400
        

        max_expansions = 2000
        expansions = 0

        while frontier:
            expansions += 1
            if expansions > max_expansions:
                return []
                
            _, current, t = heapq.heappop(frontier)
            
            if current == goal_loc:
                path = []
                curr_state = (current, t)
                while came_from[curr_state] is not None:
                    path.append(curr_state[0])
                    curr_state = came_from[curr_state]
                path.reverse()
                return path
                
            if t >= max_time_depth: continue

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
                        
        return []