import random

class Task:
    def __init__(self, task_id, pickup_loc, delivery_loc):
        self.id = task_id
        self.pickup = pickup_loc
        self.delivery = delivery_loc

class TaskManager:
    def __init__(self, env, total_tasks=5000, tasks_per_step=50):
        self.env = env
        self.total_tasks = total_tasks
        
        # As per ICAART Section 4.1: "introduced at a rate of 50 tasks per timestep"
        self.tasks_per_step = tasks_per_step
        
        self.generated_tasks_count = 0
        self.unassigned_tasks = []
        self.completed_tasks = 0

    def generate_tasks_for_timestep(self, timestep):
        """Generates a strict batch of tasks per timestep."""
        tasks_to_generate = min(self.tasks_per_step, self.total_tasks - self.generated_tasks_count)
        
        new_tasks = []
        for _ in range(tasks_to_generate):
            # As per ICAART Section 4.1: "randomly selecting a pickup location... and a delivery location"
            p_loc = random.choice(self.env.pickup_locations)
            d_loc = random.choice(self.env.delivery_locations)
            
            task = Task(self.generated_tasks_count, p_loc, d_loc)
            new_tasks.append(task)
            self.unassigned_tasks.append(task)
            self.generated_tasks_count += 1
            
        # if new_tasks and timestep % 10 == 0:
        #     print(f"[DEBUG-SPAWN] T={timestep} | Total Spawned: {self.generated_tasks_count}/{self.total_tasks} | Example: {new_tasks[0].pickup} -> {new_tasks[0].delivery}")
            
        return new_tasks