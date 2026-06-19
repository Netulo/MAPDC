class Agent:
    def __init__(self, agent_id, start_loc, capacity, collision_avoidance=True):
        self.id = agent_id
        self.location = start_loc
        self.capacity = capacity
        self.collision_avoidance = collision_avoidance
        self.current_load = 0
        
        self.assigned_tasks = []
        self.active_deliveries = []
        
        # V_i in the paper: The dynamic list of endpoints the agent must visit
        self.waypoints = [] 
        
        # Metrics
        self.distance_traveled = 0
        self.tasks_completed = 0
        
        # TPMC Segment Path
        self.planned_path = []

    def can_pickup(self):
        """Checks if the agent has room for more items."""
        return self.current_load + len(self.assigned_tasks) < self.capacity

    def assign_task(self, task):
        """When assigned a task, its pickup location is immediately added to the waypoint list."""
        self.assigned_tasks.append(task)
        self.waypoints.append(task.pickup)

    def step(self, router, current_time):
        """Executes the TPMC Segment-by-Segment movement logic."""
        
        # 1. IDLE LOGIC: If no waypoints, stop exactly where we are.
        # (Strict academic rule: no 'Safe Havens', agents simply park in place)
        if not self.waypoints:
            if self.collision_avoidance:
                # Reserve our current footprint infinitely into the future to act as an obstacle
                for i in range(1, 10):
                    router.reservations[(self.location, current_time + i)] = self.id
            return

        # 2. TPMC TARGET SELECTION: Always target the closest waypoint in V_i
        target = min(self.waypoints, key=lambda wp: router.distance(self.location, wp))

        # 3. TASK PROCESSING: Check if we have arrived at our target
        if self.location == target:
            self.waypoints.remove(target)
            self.planned_path = [] 
            
            # Reserve the spot while loading/unloading (takes 1 timestep)
            if self.collision_avoidance:
                router.reservations[(self.location, current_time)] = self.id
                router.reservations[(self.location, current_time + 1)] = self.id
            
            # Is it a pickup?
            for task in list(self.assigned_tasks):
                if task.pickup == target:
                    self.assigned_tasks.remove(task)
                    self.active_deliveries.append(task)
                    # Once picked up, the delivery location is added to the waypoint list V_i
                    self.waypoints.append(task.delivery)
                    self.current_load += 1
                    return 
                    
            # Is it a delivery?
            for task in list(self.active_deliveries):
                if task.delivery == target:
                    self.active_deliveries.remove(task)
                    self.current_load -= 1
                    self.tasks_completed += 1
                    return 

        # 4. PATHFINDING & MOVEMENT
        if self.collision_avoidance:
            # TRUE MAPF: Space-Time A* Segment Planning
            if not self.planned_path:
                self.planned_path = router.space_time_a_star(self.location, target, current_time, self.id)
                if self.planned_path:
                    # Lock in the reservations for this segment
                    for t_offset, loc in enumerate(self.planned_path):
                        router.reservations[(loc, current_time + t_offset + 1)] = self.id
                else:
                    # Path is completely blocked, wait in place
                    router.reservations[(self.location, current_time + 1)] = self.id
                    return
                    
            if self.planned_path:
                next_loc = self.planned_path[0]
                
                # Dynamic Paranoia Check: Ensure nobody swapped or stole our reserved spot
                if router.is_reserved(next_loc, current_time, self.location, self.id):
                    self.planned_path = []
                    router.reservations[(self.location, current_time)] = self.id
                    router.reservations[(self.location, current_time + 1)] = self.id 
                    return
                    
                self.location = self.planned_path.pop(0)
                self.distance_traveled += 1
                
        else:
            # GHOST PROTOCOL: Ignore collisions entirely (used for benchmark lower bounds)
            path = router.a_star_search(self.location, target)
            if path:
                self.location = path[0]
                self.distance_traveled += 1