import gymnasium as gym
from gymnasium import spaces
import numpy as np

class WindyFieldEnv(gym.Env):
    def __init__(self):
        super(WindyFieldEnv, self).__init__()
        self.grid_size = 21 # Your new height/width
        
        # This creates a smooth gradient from -10 to 20 and back to -10
        # exactly the length of your grid_size
        x_coords = np.linspace(0, 10, self.grid_size)
        self.goal_rewards = np.interp(x_coords, [0, 5, 10], [-10, 20, -10])
        
        self.observation_space = spaces.Box(low=0, high=self.grid_size-1, shape=(2,), dtype=np.float32)
        self.reset()    

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        random_x = self.np_random.integers(0, self.grid_size)
        self.state = np.array([random_x, 0], dtype=np.float32)
        
        return self.state, {}

    import numpy as np

    def get_wind_shift(self, x):
        """
        Calculates wind shift based on proximity to edges.
        Near left (0): blows Right (+).
        Near right (10): blows Left (-).
        """
        grid_center = self.grid_size // 2  # Typically 5
        # Calculate distance from center (0 at middle, 5 at edges)
        dist_from_center = abs(x - grid_center)
        
        wind_prob = 0.1 + (dist_from_center / grid_center) * 0.5
        
        power = 1 if dist_from_center < 3 else 2
        
        # Determine if wind occurs
        if np.random.rand() < wind_prob:
            direction = 1 if x < grid_center else -1
            return direction * power
        
        return 0
            
            
    def step(self, action):
        x, y = self.state
        grid_center = self.grid_size // 2  # Middle index (usually 5)
        
        # 1. Calculate Dynamic Wind Effect
        # Distance from center (0 at middle, 5 at edges)
        dist_from_center = abs(x - grid_center)
        
        # Probability: 10% at center, scales up to 60% at edges
        wind_prob = 0.1 + (dist_from_center / grid_center) * 0.5
        
        # Power: 1 cell shift usually, 2 cells if very close to edges (dist >= 4)
        wind_power = 2 if dist_from_center >= 4 else 1
        wind_direction = 1 if x < grid_center else -1
        
        # Apply wind shift based on probability
        wind_shift = 0
        if np.random.rand() < wind_prob:
            wind_shift = wind_direction * wind_power

        if action == 0:   # Up
            y += 1
        elif action == 1: # Left
            x -= 1
        elif action == 2: # Right
            x += 1
        
        # 3. Combine Action + Wind and Clip
        x = np.clip(x + wind_shift, 0, self.grid_size - 1)
        y = np.clip(y, 0, self.grid_size - 1)
        
        self.state = np.array([x, y], dtype=np.float32)
        
        # 4. Check Termination & Reward
        # If y reaches the top (10), the episode ends
        terminated = bool(y == self.grid_size - 1)
        
        # Reward logic: Goal reward at the top, otherwise -1 per step
        # Center column has reward = 2 , left and right center = 1 
        
        
        if terminated:
            # Calculate distance from the perfect center (5)
            dist = abs(x - 10)
            
            
            #setup reward base on distance from center to the edge 
            reward = 20 - (dist * 4) 
        else:
            # Small penalty to encourage speed
            reward = -0.1
        
            
        return self.state, reward, terminated, False, {}