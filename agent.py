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
        self.planned_path = []

    def can_pickup(self):
        return self.current_load + len(self.assigned_tasks) < self.capacity

    def rebuild_waypoints(self):
        """Maps out the entire required sequence of visits."""
        self.waypoints = []
        for task in self.active_deliveries:
            self.waypoints.append(task.delivery)
        for task in self.assigned_tasks:
            self.waypoints.append(task.pickup)
            self.waypoints.append(task.delivery)

    def assign_task(self, task, router, current_time):
        if self.collision_avoidance:
            router.clear_agent_reservations(self.id, current_time)
        self.assigned_tasks.append(task)
        self.rebuild_waypoints()
        self.planned_path = [] # Force calculation of a new Full Trajectory

    def protect_footprint(self, router, current_time):
        """Aggressive lock on the present, polite projection into the future."""
        # 1. Circuit Breaker: Physically claim immediate reality to stop incoming crashes
        router.reservations[(self.location, current_time)] = self.id
        router.reservations[(self.location, current_time + 1)] = self.id
        router.reservations[(self.location, current_time + 2)] = self.id
        
        # 2. Infinite Shadow: Politely cast forward until blocked by another moving agent
        for i in range(3, 200):
            t = current_time + i
            if router.reservations.get((self.location, t)) not in [None, self.id]:
                break
            router.reservations[(self.location, t)] = self.id

    def step(self, router, current_time):
        # ==========================================================
        # 1. FULL-TRAJECTORY PLANNING
        # ==========================================================
        if self.collision_avoidance and not self.planned_path:
            planning_waypoints = list(self.waypoints)
            
            # Ensure the trajectory always ends at a Safe Haven so we park safely
            last_loc = planning_waypoints[-1] if planning_waypoints else self.location
            if last_loc not in router.env.safe_havens:
                sh = min(router.env.safe_havens, key=lambda s: router.distance(last_loc, s))
                planning_waypoints.append(sh)
                
            router.clear_agent_reservations(self.id, current_time)
            full_path = []
            curr_loc = self.location
            curr_time_sim = current_time
            path_found = True
            
            # Stitch segment by segment
            for i, wp in enumerate(planning_waypoints):
                segment = router.space_time_a_star(curr_loc, wp, curr_time_sim, self.id)
                
                if not segment and curr_loc != wp:
                    path_found = False
                    break
                    
                full_path.extend(segment)
                curr_time_sim += len(segment)
                curr_loc = wp
                
                # Add 1 turn for processing (Wait in place) at tasks, but not at the final Safe Haven
                if i < len(planning_waypoints) - 1:
                    full_path.append(curr_loc)
                    curr_time_sim += 1
                    
            if path_found:
                self.planned_path = full_path
                # Lock in the travel timeline
                for t_offset, loc in enumerate(self.planned_path):
                    router.reservations[(loc, current_time + 1 + t_offset)] = self.id
                
                # Drop an infinite wall at the final Safe Haven destination
                arrival_time = current_time + len(self.planned_path)
                for i in range(200):
                    router.reservations[(self.planned_path[-1], arrival_time + i)] = self.id
            else:
                # Queue too long, Wait safely in place
                self.protect_footprint(router, current_time)
                return

        # ==========================================================
        # 2. EXECUTION
        # ==========================================================
        if self.collision_avoidance:
            if self.planned_path:
                next_loc = self.planned_path[0]
                
                # Paranoia verification (Should be rare with full trajectories)
                if router.is_reserved(next_loc, current_time + 1, self.location, self.id):
                    router.clear_agent_reservations(self.id, current_time)
                    self.planned_path = []
                    self.protect_footprint(router, current_time)
                    return
                    
                old_loc = self.location
                self.location = self.planned_path.pop(0)
                if self.location != old_loc:
                    self.distance_traveled += 1
                    
                # Task Processing
                if self.waypoints and self.location == self.waypoints[0]:
                    target = self.waypoints.pop(0)
                    task_processed = False
                    for task in list(self.assigned_tasks):
                        if task.pickup == target:
                            self.assigned_tasks.remove(task)
                            self.active_deliveries.append(task)
                            self.current_load += 1
                            self.tasks_completed += 1
                            task_processed = True
                            break
                    if not task_processed:
                        for task in list(self.active_deliveries):
                            if task.delivery == target:
                                self.active_deliveries.remove(task)
                                self.current_load -= 1
                                self.tasks_completed += 1
                                break
            else:
                self.protect_footprint(router, current_time)
                
        else:
            # Ghost Protocol (Visual mode only)
            if not self.waypoints:
                if self.location not in router.env.safe_havens:
                    sh = min(router.env.safe_havens, key=lambda s: router.distance(self.location, s))
                    self.waypoints.append(sh)
                else: return
            target = self.waypoints[0]
            if self.location == target:
                self.waypoints.pop(0)
                task_processed = False
                for task in list(self.assigned_tasks):
                    if task.pickup == target:
                        self.assigned_tasks.remove(task)
                        self.active_deliveries.append(task)
                        self.current_load += 1
                        self.tasks_completed += 1
                        task_processed = True
                        break
                if not task_processed:
                    for task in list(self.active_deliveries):
                        if task.delivery == target:
                            self.active_deliveries.remove(task)
                            self.current_load -= 1
                            self.tasks_completed += 1
                            break
            else:
                path = router.a_star_search(self.location, target)
                if path:
                    self.location = path[0]
                    self.distance_traveled += 1