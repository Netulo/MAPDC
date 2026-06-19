import heapq

class Router:
    def __init__(self, env):
        self.env = env
        self.reservations = {}

    def distance(self, loc1, loc2):
        """Manhattan distance heuristic for A* and TPMC target selection."""
        return abs(loc1[0] - loc2[0]) + abs(loc1[1] - loc2[1])

    def assign_tasks_nearest_pickup(self, agents, unassigned_tasks, current_time):
        """
        BASELINE METHOD (D_{a2p}): Section 3.1 of ICAART.
        Assigns tasks based strictly on shortest-path distance to pickup.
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

    def is_reserved(self, nxt_loc, nxt_time, current_loc, agent_id):
        """Strict MAPF collision detection based on the Token Passing table."""
        # 1. Vertex Collision: Is another agent occupying this tile at the target time?
        if self.reservations.get((nxt_loc, nxt_time)) not in (None, agent_id):
            return True
            
        # 2. Edge Collision: Are two agents swapping tiles at the exact same timestep?
        occupant_now = self.reservations.get((nxt_loc, nxt_time - 1))
        if occupant_now is not None and occupant_now != agent_id:
            occupant_next = self.reservations.get((current_loc, nxt_time))
            if occupant_now == occupant_next:
                return True
                
        return False

    def clear_agent_reservations(self, agent_id, current_time):
        """Wipes future reservations if an agent needs to recalculate its path."""
        keys_to_delete = [k for k, v in self.reservations.items() if v == agent_id and k[1] >= current_time]
        for key in keys_to_delete:
            del self.reservations[key]

    def a_star_search(self, start, goal):
        """Standard 2D A* for the Ghost Protocol baseline."""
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
        """
        True MAPF 3D A*. Uses (location, time) caching.
        Includes a 'Wait in Place' move (dx=0, dy=0) for temporal queuing.
        """
        if start_loc == goal_loc: return []
        
        frontier = []
        heapq.heappush(frontier, (0, start_loc, start_time))
        came_from = {(start_loc, start_time): None}
        cost_so_far = {(start_loc, start_time): 0}
        
        # Maximum horizon to prevent infinite loops if completely surrounded
        max_time_depth = start_time + 100 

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
                
            if t >= max_time_depth: continue

            # Allowed moves: Wait in place, Up, Down, Left, Right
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