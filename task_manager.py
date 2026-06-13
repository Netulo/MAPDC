import random

class Task:
    def __init__(self, task_id, pickup_loc, delivery_loc):
        self.id = task_id
        self.pickup = pickup_loc
        self.delivery = delivery_loc

class TaskManager:
    def __init__(self, env, total_tasks=5000, tasks_per_step=50, dynamic_arrival=False):
        self.env = env
        self.total_tasks = total_tasks
        self.tasks_per_step = tasks_per_step
        self.dynamic_arrival = dynamic_arrival  # Toggle for "Black Friday" mode
        
        self.generated_tasks_count = 0
        self.unassigned_tasks = []
        self.completed_tasks = 0

    def generate_tasks_for_timestep(self, timestep):
        """Generates a batch of tasks, with optional burst mechanics based on time."""
        if self.dynamic_arrival:
            # BURST MODE: Quiet periods punctuated by massive spikes every 150 timesteps
            if timestep % 150 == 0:
                current_rate = 600  # Massive incoming truckload
            else:
                current_rate = 10   # Quiet period
        else:
            # STANDARD MODE: Steady, predictable flow (e.g., 50 per step)
            current_rate = self.tasks_per_step
            
        # Ensure we don't generate more tasks than our total limit
        tasks_to_generate = min(current_rate, self.total_tasks - self.generated_tasks_count)
        
        new_tasks = []
        for _ in range(tasks_to_generate):
            p_loc = random.choice(self.env.pickup_locations)
            d_loc = random.choice(self.env.delivery_locations)
            
            task = Task(self.generated_tasks_count, p_loc, d_loc)
            new_tasks.append(task)
            self.unassigned_tasks.append(task)
            
            self.generated_tasks_count += 1
            
        return new_tasks