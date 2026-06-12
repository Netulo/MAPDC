class Agent:
    def __init__(self, agent_id, start_loc, capacity):
        self.id = agent_id
        self.location = start_loc
        self.capacity = capacity
        self.current_load = 0
        self.active_deliveries = []
        self.distance_traveled = 0
        self.tasks_completed = 0
        
        # Tasks currently assigned to the agent (T_i in literature)
        self.assigned_tasks = []
        
        # Unvisited task endpoints the agent must navigate to (V_i in literature)
        self.waypoints = []

    def can_pickup(self):
        """Checks if the agent has room, accounting for tasks it is already on route to get."""
        future_load = self.current_load + len(self.assigned_tasks)
        return future_load < self.capacity

    def assign_task(self, task):
        """Assigns a task and adds its pickup location to the waypoint list."""
        self.assigned_tasks.append(task)
        self.waypoints.append(task.pickup)
        
    def __repr__(self):
        return f"Agent-{self.id} (Loc: {self.location}, Load: {self.current_load}/{self.capacity})"
    
    def step(self, router):
        """Executes one timestep of movement or action for the agent."""
        if not self.waypoints:
            return  # Idle, nothing to do

        # Target Selection: Always select the CLOSEST waypoint as the next target
        target = min(self.waypoints, key=lambda wp: router.distance(self.location, wp))

        # 1. Check if we have arrived at our target
        if self.location == target:
            self.waypoints.remove(target)  # Target reached, remove it
            
            # Are we picking up an item?
            for task in list(self.assigned_tasks):
                if task.pickup == target:
                    self.assigned_tasks.remove(task)
                    self.active_deliveries.append(task)
                    self.waypoints.append(task.delivery) # Now we must deliver it
                    self.current_load += 1
                    print(f"[ACTION] Agent-{self.id} PICKED UP item at {target}. Load: {self.current_load}/{self.capacity}")
                    return  # Action takes 1 timestep
                    
            # Are we delivering an item?
            for task in list(self.active_deliveries):
                if task.delivery == target:
                    self.active_deliveries.remove(task)
                    self.current_load -= 1
                    self.tasks_completed += 1  # TRACK COMPLETIONS
                    print(f"[ACTION] Agent-{self.id} DELIVERED item at {target}. Load: {self.current_load}/{self.capacity}")
                    return  # Action takes 1 timestep

        # 2. If not at target, move one step towards it
        path = router.a_star_search(self.location, target)
        if path:
            self.location = path[0]  # Move to the first node in the calculated path
            self.distance_traveled += 1