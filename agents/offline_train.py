"""
简化版离线训练脚本 - 只做行为克隆并评估性能
支持DQN、PPO、A2C三种算法的模仿学习
"""

import sys
import os

# 添加项目根目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

import pickle
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import argparse

# =============== 导入本地模块 ===============
try:
    from cartpole_dqn import DQNSolver, DQNConfig
    print("✅ 成功导入 cartpole_dqn")
except ImportError as e:
    print(f"❌ 导入错误 DQN: {e}")
    DQNSolver = None

try:
    from cartpole_ppo import PPOSolver, PPOConfig
    print("✅ 成功导入 cartpole_ppo")
except ImportError as e:
    print(f"❌ 导入错误 PPO: {e}")
    PPOSolver = None

try:
    from A2C import A2CAgent, A2CConfig
    print("✅ 成功导入 A2C")
except ImportError as e:
    print(f"❌ 导入错误 A2C: {e}")
    A2CAgent = None

# =============== 行为克隆模型 ===============
class BCNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim)
        )

    def forward(self, x):
        return self.net(x)

class BehaviorCloningAgent:
    def __init__(self, obs_dim: int, act_dim: int):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = BCNet(obs_dim, act_dim).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.policy.parameters(), lr=1e-3)

    def train(self, states, actions, epochs=50, batch_size=32):
        """训练行为克隆模型"""
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)

        self.policy.train()

        for epoch in range(epochs):
            # 打乱数据
            indices = torch.randperm(len(states_tensor))

            for i in range(0, len(states_tensor), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]

                self.optimizer.zero_grad()
                outputs = self.policy(batch_states)
                loss = self.criterion(outputs, batch_actions)
                loss.backward()
                self.optimizer.step()

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: Loss = {loss.item():.4f}")

    def act(self, state):
        """选择动作"""
        self.policy.eval()
        state = np.asarray(state, dtype=np.float32)
        if state.ndim == 1:
            state = state[None, :]

        state_tensor = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            logits = self.policy(state_tensor)
            action = torch.argmax(logits, dim=1).item()

        return action

    def save(self, path):
        """保存模型"""
        torch.save(self.policy.state_dict(), path)
        print(f" 模型保存到 {path}")

    def load(self, path):
        """加载模型"""
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        print(f"从 {path} 加载模型")

# =============== 专家模型加载 ===============
def load_expert_model(algorithm: str, obs_dim: int, act_dim: int):
    """加载预训练的专家模型"""
    model_path = f"models/cartpole_{algorithm}.torch"

    if not os.path.exists(model_path):
        print(f" 专家模型 {model_path} 不存在")
        return None

    if algorithm == "dqn" and DQNSolver is not None:
        agent = DQNSolver(obs_dim, act_dim, cfg=DQNConfig())
        agent.load(model_path)
        print(f"✅ 加载 DQN 专家模型")
    elif algorithm == "ppo" and PPOSolver is not None:
        agent = PPOSolver(obs_dim, act_dim, cfg=PPOConfig())
        agent.load(model_path)
        print(f"✅ 加载 PPO 专家模型")
    elif algorithm == "a2c" and A2CAgent is not None:
        agent = A2CAgent(obs_dim, act_dim, config=A2CConfig())
        agent.load(model_path)
        print(f"✅ 加载 A2C 专家模型")
    else:
        print(f"❌ 不支持算法: {algorithm}")
        return None

    return agent

# =============== 收集专家数据 ===============
def collect_expert_data(algorithm: str, num_episodes: int = 50):
    """从专家模型收集演示数据"""
    print(f"\n🔍 从 {algorithm.upper()} 收集专家数据...")

    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # 加载专家模型
    expert = load_expert_model(algorithm, obs_dim, act_dim)
    if expert is None:
        env.close()
        return None

    states, actions = [], []

    for ep in range(num_episodes):
        state, _ = env.reset()
        done = False

        while not done:
            # 使用专家策略选择动作
            action = expert.act(state.reshape(1, -1), evaluation_mode=True)
            states.append(state)
            actions.append(action)

            # 执行动作
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state

        if (ep + 1) % 10 == 0:
            print(f"  已收集 {ep+1}/{num_episodes} 个episodes")

    env.close()

    dataset = {
        'states': np.array(states, dtype=np.float32),
        'actions': np.array(actions, dtype=np.int64)
    }

    # 保存数据集
    dataset_path = f"datasets/expert_{algorithm}.pkl"
    os.makedirs("datasets", exist_ok=True)
    with open(dataset_path, 'wb') as f:
        pickle.dump(dataset, f)

    print(f"💾 收集到 {len(states)} 个样本，保存到 {dataset_path}")
    return dataset_path

# =============== 训练行为克隆 ===============
def train_behavior_cloning(dataset_path: str):
    """训练行为克隆模型"""
    print(f"\n🎯 训练行为克隆模型...")

    if not os.path.exists(dataset_path):
        print(f"❌ 数据集 {dataset_path} 不存在")
        return None

    # 加载数据集
    with open(dataset_path, 'rb') as f:
        dataset = pickle.load(f)

    states = dataset['states']
    actions = dataset['actions']

    obs_dim = states.shape[1]
    act_dim = len(np.unique(actions))

    print(f"  数据量: {len(states)} 个样本")
    print(f"  状态维度: {obs_dim}, 动作维度: {act_dim}")

    # 创建并训练行为克隆模型
    bc_agent = BehaviorCloningAgent(obs_dim, act_dim)
    bc_agent.train(states, actions)

    # 保存模型
    model_name = os.path.basename(dataset_path).replace('.pkl', '.pth')
    model_path = f"models/bc_{model_name}"
    os.makedirs("models", exist_ok=True)
    bc_agent.save(model_path)

    return bc_agent

# =============== 评估模型 ===============
def evaluate_agent(agent, agent_name: str = "BC", num_episodes: int = 50):
    """评估智能体性能"""
    print(f"\n📈 评估 {agent_name}...")

    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]

    scores = []

    for ep in range(num_episodes):
        state, _ = env.reset()
        done = False
        steps = 0

        while not done and steps < 500:
            action = agent.act(state.reshape(1, -1))
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            steps += 1

        scores.append(steps)

        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{num_episodes}: {steps} 分")

    env.close()

    # 计算统计信息
    avg_score = np.mean(scores)
    std_score = np.std(scores)
    success_rate = np.mean([1 if s >= 475 else 0 for s in scores])

    print(f"\n🎯 {agent_name} 评估结果:")
    print(f"  平均分: {avg_score:.1f} ± {std_score:.1f}")
    print(f"  最高分: {max(scores)}")
    print(f"  最低分: {min(scores)}")
    print(f"  成功率 (≥475): {success_rate:.1%}")
    print(f"  达标次数: {sum(1 for s in scores if s >= 475)}/{num_episodes}")

    # 判断是否达标
    if avg_score >= 475 and success_rate >= 0.8:
        print(f"✅ {agent_name} 通过测试！")
        return True, avg_score, success_rate
    else:
        print(f"❌ {agent_name} 未通过测试")
        return False, avg_score, success_rate

# =============== 主函数 ===============
def main():
    parser = argparse.ArgumentParser(description="简化版离线训练")
    parser.add_argument("--algorithm", type=str, default="dqn",
                       choices=["dqn", "ppo", "a2c", "all"],
                       help="要模仿的算法")
    parser.add_argument("--episodes", type=int, default=50,
                       help="收集的episodes数量")
    parser.add_argument("--eval_episodes", type=int, default=50,
                       help="评估的episodes数量")

    args = parser.parse_args()

    print("=" * 60)
    print("🤖 简化版离线训练系统")
    print("=" * 60)
    print(f"目标算法: {args.algorithm.upper()}")
    print(f"收集数据: {args.episodes} episodes")
    print(f"评估次数: {args.eval_episodes} episodes")
    print("=" * 60)

    # 检查算法模块
    algorithms = []
    if args.algorithm == "all":
        algorithms = ["dqn", "ppo", "a2c"]
    else:
        algorithms = [args.algorithm]

    results = []

    for algo in algorithms:
        print(f"\n🚀 开始处理 {algo.upper()} 算法")
        print("-" * 40)

        # 1. 收集专家数据
        dataset_path = collect_expert_data(algo, args.episodes)
        if dataset_path is None:
            continue

        # 2. 训练行为克隆
        bc_agent = train_behavior_cloning(dataset_path)
        if bc_agent is None:
            continue

        # 3. 评估行为克隆
        passed, avg_score, success_rate = evaluate_agent(
            bc_agent, f"BC-{algo.upper()}", args.eval_episodes
        )

        results.append({
            'algorithm': algo,
            'passed': passed,
            'avg_score': avg_score,
            'success_rate': success_rate
        })

        print("-" * 40)

    # 打印最终结果
    print("\n" + "=" * 60)
    print("🎯 最终结果总结")
    print("=" * 60)

    for result in results:
        status = "✅ 通过" if result['passed'] else "❌ 未通过"
        print(f"{result['algorithm'].upper():<8} {status:<12} "
              f"平均分: {result['avg_score']:6.1f}  成功率: {result['success_rate']:6.1%}")

    # 统计通过率
    passed_count = sum(1 for r in results if r['passed'])
    total_count = len(results)

    print(f"\n📊 总计: {passed_count}/{total_count} 个算法通过测试")

    if passed_count == total_count and total_count > 0:
        print("🎉 所有算法都成功模仿！")
    elif passed_count > 0:
        print(f"⚠️  部分算法通过测试")
    else:
        print("😞 没有算法通过测试")

    print("=" * 60)

if __name__ == "__main__":
    main()