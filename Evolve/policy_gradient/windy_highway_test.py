import numpy as np
import matplotlib.pyplot as plt
import time
from envs.world import WindyFieldEnv
from reinforce.agent import ReinforceAgent

def visualize_agent(model_path, num_episodes=10):
    # 1. Setup Environment and Agent
    env = WindyFieldEnv()
    agent = ReinforceAgent(n_obs=2, n_act=3)
    
    # 2. Load the trained model
    print(f"Loading model from {model_path}...")
    agent.load(model_path)
    
    # Setup the Plotting window
    plt.ion() # Interactive mode on
    fig, ax = plt.subplots(figsize=(8, 6))

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
        print(f"Starting Episode {ep + 1}")
        
        while not done:
            # Instead of sampling, we pick the max probability for visualization
            state_input = np.array([obs / 10.0], dtype=np.float32)
            probs = agent.model(state_input, training=False).numpy()[0]
            action = np.argmax(probs) 
            
            # 4. Step the environment
            next_obs, reward, done, _, _ = env.step(action)
            obs = next_obs
            total_reward += reward
            step_count += 1
            
            # 5. Render the Grid
            ax.clear()
            grid = np.zeros((env.grid_size, env.grid_size))
            grid[env.grid_size-1, :] = env.goal_rewards # Show goal values
            
            # Draw the background grid
            im = ax.imshow(grid, origin='lower', cmap='RdYlGn', vmin=-10, vmax=20)
            
            # Draw the Agent (Blue Circle)
            ax.plot(obs[0], obs[1], 'bo', markersize=15, label="Agent")
            
            # Formatting
            ax.set_title(f"Episode: {ep+1} | Step: {step_count} | Total Reward: {total_reward:.1f}")
            ax.set_xticks(range(20))
            ax.set_yticks(range(20))
            ax.grid(True, alpha=0.3)
            
            plt.pause(0.2) # Adjust this for speed (0.1 is fast, 0.5 is slow)
            
        print(f"Episode {ep+1} Finished! Final Reward: {total_reward}")
        time.sleep(1) # Pause before next episode

    plt.ioff()
    plt.show()

if __name__ == "__main__":
    # Ensure this path matches where your train.py saved the model
    MODEL_FILE = "checkpoint/windy_agent.weights.h5"
    visualize_agent(MODEL_FILE)