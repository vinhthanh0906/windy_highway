import os
import numpy as np
import tensorflow as tf
import keras # Keras 3 is typically imported this way or via tf.keras

class ReinforceAgent:
    def __init__(self, n_obs, n_act, lr=0.002, gamma=0.99):
        self.n_obs = n_obs
        self.n_act = n_act
        self.gamma = gamma
        self.optimizer = keras.optimizers.Adam(learning_rate=lr)
        
        # Build the Policy Network
        self.model = self._build_model()

    def _build_model(self):
        """Creates a simple MLP policy network."""
        
        #DQN 
        model = keras.Sequential([
            keras.layers.Input(shape=(self.n_obs,)),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(self.n_act, activation='softmax') # Output probabilities
        ])
        return model

    def get_action(self, state):
        """Samples an action based on the current policy."""
        

        # Add batch dimension and convert to tensor
        state = np.array([state / 10.0], dtype=np.float32) 
        probs = self.model(state, training=False)
        
        # Choice based on probabilities, pick up the highest probability action 
        action = np.random.choice(self.n_act, p=probs.numpy()[0])
        return action

    def update(self, states, actions, returns):
        """
        Policy Gradient Update (REINFORCE).
        Loss = -log(prob) * Returns
        """
        
        
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.int32)
        returns = tf.convert_to_tensor(returns, dtype=tf.float32)

        with tf.GradientTape() as tape:
            # Get action probabilities from the model
            probs = self.model(states, training=True)
            
            # Calculate the log probability of the actions actually taken
            # We use sparse_categorical_crossentropy as a shortcut for -log(P(a|s))
            neg_log_probs = keras.losses.sparse_categorical_crossentropy(
                actions, probs, from_logits=False
            )
            
            # Scale by the returns (The Policy Gradient Theorem)
            loss = tf.reduce_mean(neg_log_probs * returns)

        #Apply gradients
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

    def save(self, path):
        """Saves model in Keras native format (.keras) or weights."""
        # Ensure the directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"Model saved to {path}")



    def load(self, path):
        """Loads a saved Keras model."""
        if os.path.exists(path):
            self.model = keras.models.load_model(path)
            print(f"Model loaded from {path}")
        else:
            print(f"No model found at {path}")