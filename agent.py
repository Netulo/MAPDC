class Agent:
    def __init__(self, agent_id, start_loc, capacity, collision_avoidance=False):
        self.id = agent_id
        self.location = start_loc
        self.capacity = capacity
        self.collision_avoidance = collision_avoidance
        self.current_load = 0
        
        self.assigned_tasks = []
        self.waypoints = []
        self.active_deliveries = []
        
        self.distance_traveled = 0
        self.tasks_completed = 0
        self.visited_nodes = {start_loc} 
        
        self.planned_path = []
        self.blocked_timeout = 0

    def can_pickup(self):
        """Checks if the agent has room, accounting for tasks it is already on route to get."""
        future_load = self.current_load + len(self.assigned_tasks)
        return future_load < self.capacity

    def assign_task(self, task):
        self.assigned_tasks.append(task)
        self.waypoints.append(task.pickup)

    def step(self, router, current_time):
        """Executes movement by branching between Ghost Protocol and True MAPF."""

        if not self.waypoints:
            return

        target = min(self.waypoints, key=lambda wp: router.distance(self.location, wp))

        if self.location == target:
            self.waypoints.remove(target)
            self.planned_path = []
            
            if self.collision_avoidance:
                router.reservations[(self.location, current_time)] = self.id
                router.reservations[(self.location, current_time + 1)] = self.id
            
            for task in list(self.assigned_tasks):
                if task.pickup == target:
                    self.assigned_tasks.remove(task)
                    self.active_deliveries.append(task)
                    self.waypoints.append(task.delivery)
                    self.current_load += 1
                    return
                    
            for task in list(self.active_deliveries):
                if task.delivery == target:
                    self.active_deliveries.remove(task)
                    self.current_load -= 1
                    self.tasks_completed += 1
                    return

        if self.collision_avoidance:
            if not self.planned_path:
                new_path = router.space_time_a_star(self.location, target, current_time, self.id)
                if new_path:
                    self.planned_path = new_path
                    for t_offset, loc in enumerate(self.planned_path):
                        router.reservations[(loc, current_time + t_offset + 1)] = self.id
                    
                    arrival_time = current_time + len(self.planned_path)
                    router.reservations[(self.planned_path[-1], arrival_time)] = self.id
                    router.reservations[(self.planned_path[-1], arrival_time + 1)] = self.id
                else:
                    self.blocked_timeout = 3
                    for i in range(1, 5):
                        router.reservations[(self.location, current_time + i)] = self.id
                    return
                    
            if self.planned_path:
                next_loc = self.planned_path[0]
                if router.is_reserved(next_loc, current_time + 1, self.location, self.id):
                    self.planned_path = []
                    router.reservations[(self.location, current_time)] = self.id
                    router.reservations[(self.location, current_time + 1)] = self.id
                    self.blocked_timeout = 2
                    return
                    
                self.location = self.planned_path.pop(0)
                self.distance_traveled += 1
                self.visited_nodes.add(self.location)
                
        else:
            path = router.a_star_search(self.location, target)
            if path:
                self.location = path[0]
                self.distance_traveled += 1
                self.visited_nodes.add(self.location)