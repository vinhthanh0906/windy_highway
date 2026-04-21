import os
import numpy as np
from envs.world import WindyFieldEnv
from reinforce.agent import ReinforceAgent

def get_discounted_returns(rewards, gamma):
    """Calculates the cumulative discounted reward for each step."""
    returns = np.zeros_like(rewards, dtype=np.float32)
    running_add = 0
    for t in reversed(range(len(rewards))):
        running_add = running_add * gamma + rewards[t]
        returns[t] = running_add
    
    # Standardize to stabilize gradients (the 'Baseline' trick)
    if len(returns) > 1:
        returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
    return returns

def main():
    # --- Configuration ---
    SAVE_DIR = "checkpoint"
    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)
    
    num_episodes = 2000
    gamma = 0.99
    
    # --- Initialize ---
    env = WindyFieldEnv()
    # obs_shape is 2 (x, y), actions is 3 (Up, Left, Right)
    agent = ReinforceAgent(n_obs=2, n_act=3, lr=0.002, gamma=gamma)
    
    print(f"Starting Training: {num_episodes} episodes...")

    for ep in range(num_episodes + 1):
        obs, _ = env.reset()
        states, actions, rewards = [], [], []
        done = False
        
        # --- Run one episode ---
        while not done:
            action = agent.get_action(obs)
            next_obs, reward, done, _, _ = env.step(action)
            
            # Record transition (Normalize obs for the network)
            states.append(obs / 10.0) 
            actions.append(action)
            rewards.append(reward)
            
            obs = next_obs
        
        # --- Training Update ---
        # Convert rewards into discounted returns
        returns = get_discounted_returns(rewards, gamma)
        
        # Feed the entire episode batch to the agent
        agent.update(np.array(states), np.array(actions), returns)
        
        # --- Logging ---
        if ep % 100 == 0:
            print(f"Episode {ep:4d} | Total Reward: {sum(rewards):5.1f}")
        
        # --- Periodic Save ---
        if ep % 500 == 0 and ep > 0:
            save_path = os.path.join(SAVE_DIR, "windy_agent.weights.h5")
            agent.save(save_path)
            print(f"==> Model saved to {save_path}")

    print("Training Complete!")

if __name__ == "__main__":
    main()