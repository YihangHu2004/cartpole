"""
Dataset Collector for Offline RL / Imitation Learning
----------------------------------------------------
Collect expert demonstrations from trained agents or human demonstrations.
"""

import os
import pickle
import numpy as np
import gymnasium as gym
from typing import List, Tuple, Dict, Optional


class DatasetCollector:
    """
    Collect state-action pairs from various sources.
    """

    def __init__(self, env_name: str = "CartPole-v1"):
        self.env = gym.make(env_name)
        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = self.env.action_space.n
        self.datasets = {}

    def collect_from_agent(self,
                           agent,
                           num_episodes: int = 100,
                           min_score: int = 200,
                           save_path: Optional[str] = None) -> Dict:
        """
        Collect demonstrations from a trained agent.

        Args:
            agent: Trained RL agent with act() method
            num_episodes: Number of episodes to collect
            min_score: Minimum episode score to include
            save_path: Path to save the dataset

        Returns:
            dataset: Dictionary with states, actions, rewards, etc.
        """
        states, actions, rewards, next_states, dones = [], [], [], [], []
        episode_scores = []
        successful_episodes = 0

        for ep in range(num_episodes):
            state, _ = self.env.reset()
            state = np.reshape(state, (1, self.obs_dim))
            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_next_states = []
            episode_dones = []

            done = False
            steps = 0

            while not done and steps < 500:  # Max steps
                # Use greedy policy (no exploration)
                action = agent.act(state, evaluation_mode=True)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                episode_states.append(state.squeeze())
                episode_actions.append(action)
                episode_rewards.append(reward)
                episode_next_states.append(next_state)
                episode_dones.append(done)

                state = np.reshape(next_state, (1, self.obs_dim))
                steps += 1

            # Only keep high-quality episodes
            if steps >= min_score:
                states.extend(episode_states)
                actions.extend(episode_actions)
                rewards.extend(episode_rewards)
                next_states.extend(episode_next_states)
                dones.extend(episode_dones)
                episode_scores.append(steps)
                successful_episodes += 1

        dataset = {
            'states': np.array(states, dtype=np.float32),
            'actions': np.array(actions, dtype=np.int64),
            'rewards': np.array(rewards, dtype=np.float32),
            'next_states': np.array(next_states, dtype=np.float32),
            'dones': np.array(dones, dtype=np.bool_),
            'metadata': {
                'total_transitions': len(states),
                'successful_episodes': successful_episodes,
                'average_score': np.mean(episode_scores) if episode_scores else 0,
                'min_score': min(episode_scores) if episode_scores else 0,
                'max_score': max(episode_scores) if episode_scores else 0,
                'source': 'expert_agent'
            }
        }

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(dataset, f)
            print(f"[Dataset] Saved {len(states)} transitions to {save_path}")

        self.datasets['expert'] = dataset
        return dataset

    def collect_random(self,
                       num_transitions: int = 10000,
                       save_path: Optional[str] = None) -> Dict:
        """
        Collect random policy demonstrations.
        """
        states, actions = [], []

        for _ in range(num_transitions):
            state, _ = self.env.reset()
            action = self.env.action_space.sample()

            states.append(state)
            actions.append(action)

        dataset = {
            'states': np.array(states, dtype=np.float32),
            'actions': np.array(actions, dtype=np.int64),
            'metadata': {
                'total_transitions': len(states),
                'source': 'random_policy'
            }
        }

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(dataset, f)

        self.datasets['random'] = dataset
        return dataset

    def collect_human_demo(self,
                           render: bool = True,
                           save_path: Optional[str] = None) -> Dict:
        """
        Collect human demonstrations via keyboard input.
        Simple implementation for CartPole: left=0, right=1
        """
        import pygame

        pygame.init()
        screen = pygame.display.set_mode((600, 400))
        pygame.display.set_caption("Human Demonstration - CartPole")

        states, actions = [], []
        collecting = True
        episode = 0

        while collecting and episode < 10:  # Collect up to 10 episodes
            state, _ = self.env.reset()
            state = self.env.render()
            done = False

            while not done:
                if render:
                    img = self.env.render()
                    if img is not None:
                        # Convert numpy array to pygame surface
                        img = np.transpose(img, (1, 0, 2))
                        surface = pygame.surfarray.make_surface(img)
                        screen.blit(surface, (0, 0))
                        pygame.display.flip()

                # Handle keyboard input
                action = None
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        collecting = False
                        done = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_LEFT:
                            action = 0
                        elif event.key == pygame.K_RIGHT:
                            action = 1
                        elif event.key == pygame.K_ESCAPE:
                            collecting = False
                            done = True

                if action is not None:
                    next_state, _, terminated, truncated, _ = self.env.step(action)
                    done = terminated or truncated

                    states.append(state)
                    actions.append(action)
                    state = next_state

                pygame.time.wait(50)  # Control speed

            episode += 1

        pygame.quit()
        self.env.close()

        dataset = {
            'states': np.array(states, dtype=np.float32),
            'actions': np.array(actions, dtype=np.int64),
            'metadata': {
                'total_transitions': len(states),
                'source': 'human_demonstration',
                'episodes': episode
            }
        }

        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(dataset, f)

        self.datasets['human'] = dataset
        return dataset

    def mix_datasets(self,
                     dataset_paths: List[str],
                     weights: Optional[List[float]] = None,
                     save_path: Optional[str] = None) -> Dict:
        """
        Mix multiple datasets with optional weighting.
        """
        datasets = []
        for path in dataset_paths:
            with open(path, 'rb') as f:
                datasets.append(pickle.load(f))

        if weights is None:
            weights = [1.0] * len(datasets)

        # Simple concatenation with weighting
        all_states, all_actions = [], []

        for dataset, weight in zip(datasets, weights):
            num_samples = int(len(dataset['states']) * weight)
            indices = np.random.choice(len(dataset['states']),
                                       num_samples,
                                       replace=False)

            all_states.append(dataset['states'][indices])
            all_actions.append(dataset['actions'][indices])

        mixed_dataset = {
            'states': np.concatenate(all_states, axis=0),
            'actions': np.concatenate(all_actions, axis=0),
            'metadata': {
                'total_transitions': sum(len(s) for s in all_states),
                'source': 'mixed',
                'components': [d['metadata']['source'] for d in datasets],
                'weights': weights
            }
        }

        if save_path:
            with open(save_path, 'wb') as f:
                pickle.dump(mixed_dataset, f)

        return mixed_dataset

    def analyze_dataset(self, dataset_path: str):
        """Analyze and print dataset statistics."""
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)

        print("\n" + "=" * 50)
        print("DATASET ANALYSIS")
        print("=" * 50)
        print(f"Source: {dataset['metadata']['source']}")
        print(f"Total transitions: {dataset['metadata']['total_transitions']}")
        print(f"State shape: {dataset['states'].shape}")
        print(f"Action distribution:")

        if 'actions' in dataset:
            unique, counts = np.unique(dataset['actions'], return_counts=True)
            for action, count in zip(unique, counts):
                percentage = 100 * count / len(dataset['actions'])
                print(f"  Action {action}: {count} ({percentage:.1f}%)")

        # State statistics
        if len(dataset['states']) > 0:
            print(f"\nState statistics:")
            for i in range(dataset['states'].shape[1]):
                mean = dataset['states'][:, i].mean()
                std = dataset['states'][:, i].std()
                print(f"  Feature {i}: mean={mean:.3f}, std={std:.3f}")

        # Additional metadata
        for key, value in dataset['metadata'].items():
            if key not in ['source', 'total_transitions']:
                print(f"{key}: {value}")

        print("=" * 50)