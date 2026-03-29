"""
PyTorch A2C (Advantage Actor-Critic) for CartPole (Gymnasium)
-----------------------------------------------------------------
- Actor网络输出动作概率分布, Critic网络评估状态价值
- 使用优势函数减少方差: A(s,a) = R - V(s)
- 每个episode结束后更新网络(完整轨迹)
- 包含熵衰减机制，动态平衡探索与利用

阅读指南：
1) A2CAgent.__init__: 创建Actor和Critic网络, 初始化超参数
2) act(): ε-greedy动作选择(训练模式采样，评估模式贪婪)
3) step(): 存储轨迹, episode结束时调用learn()
4) learn(): 核心学习逻辑，计算优势并更新网络
5) update_entropy_coef(): 动态调整熵系数，平衡探索与利用

算法特点：
- 策略梯度：直接优化策略，支持连续动作空间
- Actor-Critic: 结合值函数估计，减少方差
- 同步更新: 相比A3C更简单, 适合单机训练
- 熵正则化：鼓励探索，防止过早收敛
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass
from typing import List, Optional

# ============================================================================
# A2C默认超参数配置
# ============================================================================

# γ (gamma): 未来奖励的折扣因子
# 作用：控制agent对长期奖励的重视程度
# 调整影响：
#   - 值越大(0.99)：更重视长期奖励，适合需要长期规划的任务
#   - 值越小(0.9)：更重视即时奖励，适合短期决策任务
#   - CartPole推荐：0.99（需要保持长期平衡）
GAMMA = 0.99

# Actor网络学习率
# 作用：控制策略网络参数更新的步长
# 调整影响：
#   - 值太大(>1e-3)：可能导致策略震荡，训练不稳定
#   - 值太小(<1e-5)：学习过慢，收敛时间长
#   - 推荐范围：1e-4 到 1e-3
ACTOR_LR = 1e-3

# Critic网络学习率  
# 作用：控制价值网络参数更新的步长
# 调整影响：
#   - 通常比Actor学习率稍小，因为Critic需要稳定估计
#   - 值太大：价值估计不稳定，影响优势计算
#   - 推荐：与Actor相同或略小(0.5-1倍)
CRITIC_LR = 1e-3

# 初始熵系数
# 作用：控制探索的程度，熵正则化项权重
# 调整影响：
#   - 值越大：探索越强，防止过早收敛到次优策略
#   - 值越小：利用越强，更快收敛但可能陷入局部最优
#   - 推荐：0.01-0.1，配合熵衰减使用
INIT_ENTROPY_COEF = 0.1

# 熵衰减率
# 作用：每N个episode衰减熵系数的比例
# 调整影响：
#   - 值越大(0.99)：衰减慢，保持探索时间长
#   - 值越小(0.9)：衰减快，更快转向利用
#   - 推荐：0.99（缓慢衰减）
ENTROPY_DECAY = 0.99

# 最小熵系数
# 作用：熵系数的下限，确保始终有最小探索
# 调整影响：
#   - 值太小(0)：可能完全停止探索
#   - 值太大：始终有较强探索，影响最终性能
#   - 推荐：0.001-0.01
MIN_ENTROPY = 0.001

# 梯度裁剪阈值
# 作用：防止梯度爆炸，将梯度范数限制在阈值内
# 调整影响：
#   - 值太大：失去裁剪作用
#   - 值太小：限制学习，可能减慢收敛
#   - 推荐：0.5-1.0
MAX_GRAD_NORM = 0.5

# ============================================================================
# 配置类
# ============================================================================

@dataclass
class A2CConfig:
    """
    A2C算法的配置类，集中管理所有超参数
    
    使用示例：
        config = A2CConfig(
            actor_lr=1e-3,          # 提高学习率加速训练
            entropy_coef=0.1,       # 初始更强探索
            entropy_decay=0.995,    # 更快衰减熵系数
        )
        agent = A2CAgent(obs_dim, act_dim, config)
    """
    gamma: float = GAMMA
    actor_lr: float = ACTOR_LR
    critic_lr: float = CRITIC_LR
    entropy_coef: float = INIT_ENTROPY_COEF      # 初始熵系数
    entropy_decay: float = ENTROPY_DECAY         # 熵衰减率
    min_entropy: float = MIN_ENTROPY             # 最小熵系数
    max_grad_norm: float = MAX_GRAD_NORM
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    debug: bool = False                          # 调试模式开关


# ============================================================================
# 神经网络定义
# ============================================================================

class ActorNet(nn.Module):
    """
    Actor网络：输入状态，输出动作概率分布
    
    网络结构：
    [obs_dim] → [64] → [64] → [act_dim] → Softmax
    
    设计要点：
    1. 两个隐藏层，每层64个神经元（适合CartPole复杂度）
    2. 最后一层无激活，由Softmax转换为概率分布
    3. Xavier初始化确保各层激活值方差稳定
    4. Softmax确保输出为有效的概率分布（和为1，每个动作概率在[0,1]）
    
    输出解释：
    - 对于CartPole(2个动作)：输出如[0.7, 0.3]表示选择动作0的概率70%，动作1的概率30%
    - 训练时从该分布采样以探索，评估时选择概率最高的动作
    """
    
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, act_dim),
        )
        
        # Xavier初始化：保持各层激活值的方差稳定
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(x)  # 原始logits值
        # Softmax将logits转换为概率分布
        # dim=-1: 在最后一个维度（动作维度）上计算
        return nn.functional.softmax(logits, dim=-1)


class CriticNet(nn.Module):
    """
    Critic网络：输入状态，输出状态价值V(s)
    
    网络结构：
    [obs_dim] → [64] → [64] → [1]
    
    设计要点：
    1. 与Actor结构相似但独立（可共享部分层，但这里简单起见分开）
    2. 最后一层线性输出，无激活函数（状态价值可以是任意实数）
    3. 输出为标量，表示当前状态的长期期望回报
    
    输出解释：
    - 正值：该状态有正面长期回报
    - 负值：该状态有负面长期回报
    - 绝对值大小：回报的多少
    """
    
    def __init__(self, obs_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        
        # Xavier初始化
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================================
# A2C智能体主类
# ============================================================================

class A2CAgent:
    """
    A2C（Advantage Actor-Critic）智能体实现
    
    核心组件：
    1. Actor网络：策略π(a|s)，输出动作概率
    2. Critic网络：值函数V(s)，评估状态价值
    3. 轨迹缓冲区：存储当前episode的(s, a, r, log_prob, value, done)
    4. 动态熵系数：随时间衰减，平衡探索与利用
    
    工作流程：
    1. 训练模式：
       act() → 采样动作并记录轨迹 → step()存储奖励 → episode结束 → learn()更新网络
    2. 评估模式：
       act(evaluation_mode=True) → 贪婪选择最优动作
    
    与DQN的主要区别：
    - DQN：值函数方法，学习Q(s,a)，ε-greedy探索
    - A2C：策略梯度方法，直接优化π(a|s)，概率采样探索
    - A2C天然支持随机策略，探索更平滑
    
    算法优势：
    1. 策略梯度直接优化目标函数
    2. Critic减少方差，加速收敛
    3. 熵正则化自动调整探索程度
    4. 同步更新简单稳定
    """
    
    def __init__(self, observation_space: int, action_space: int, config: Optional[A2CConfig] = None):
        """
        初始化A2C智能体
        
        参数：
            observation_space: 状态空间维度（如CartPole为4）
            action_space: 动作空间维度（如CartPole为2）
            config: 配置参数对象，None时使用默认配置
        
        初始化步骤：
        1. 保存维度信息
        2. 创建配置（默认或自定义）
        3. 设置计算设备（GPU/CPU）
        4. 创建Actor和Critic网络
        5. 创建优化器（分开优化，不同学习率）
        6. 初始化轨迹缓冲区
        7. 初始化计数器和动态熵系数
        
        超参数选择建议：
        - CartPole简单任务：actor_lr=3e-4, critic_lr=3e-4, entropy_coef=0.05
        - 复杂任务(如Atari)：降低学习率到1e-4，增加熵系数到0.1
        - 训练不稳定：降低学习率，增加梯度裁剪阈值
        """
        self.obs_dim = observation_space
        self.act_dim = action_space
        self.config = config or A2CConfig()
        
        # 设备选择：优先GPU加速，其次CPU
        self.device = torch.device(self.config.device)
        
        # 创建Actor和Critic网络并转移到相应设备
        self.actor = ActorNet(self.obs_dim, self.act_dim).to(self.device)
        self.critic = CriticNet(self.obs_dim).to(self.device)
        
        # 创建优化器：Actor和Critic分开优化，可设不同学习率
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(), 
            lr=self.config.actor_lr
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(), 
            lr=self.config.critic_lr
        )
        
        # 轨迹缓冲区：存储当前episode的轨迹
        self.reset_buffer()
        
        # 计数器：记录总步数和episode数
        self.steps = 0
        self.episodes = 0
        
        # 动态熵系数：随时间衰减，平衡探索与利用
        # 初始使用配置值，后续随训练衰减
        self.current_entropy_coef = self.config.entropy_coef
        
        print(f"[A2C] 初始化: 状态维度={self.obs_dim}, 动作维度={self.act_dim}")
        print(f"[A2C] 设备: {self.device}")
        print(f"[A2C] Actor学习率: {self.config.actor_lr}, Critic学习率: {self.config.critic_lr}")
        print(f"[A2C] 初始熵系数: {self.current_entropy_coef:.4f}")
        print(f"[A2C] 熵衰减率: {self.config.entropy_decay}, 最小熵: {self.config.min_entropy}")

    def reset_buffer(self):
        """
        重置轨迹缓冲区
        
        缓冲区存储当前episode的完整轨迹：
        - states: 状态序列，每个状态形状为[1, obs_dim]
        - actions: 动作序列，每个动作为整数索引
        - rewards: 奖励序列，每个奖励为浮点数
        - log_probs: 对数概率序列，用于计算策略梯度
        - values: 状态价值序列，Critic网络的输出
        - dones: 终止标志序列，标记是否为终止状态
        
        注意：每个episode结束后必须重置缓冲区
        """
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []

    def act(self, state_np: np.ndarray, evaluation_mode: bool = False) -> int:
        """
        根据当前策略选择动作
        
        参数：
            state_np: 当前状态，形状为[1, obs_dim]的numpy数组
            evaluation_mode: 评估模式标志
                - True: 评估模式，贪婪选择最优动作（无探索）
                - False: 训练模式，从概率分布采样（有探索）
        
        返回：
            action: 选择的动作索引（整数）
        
        训练模式详细过程：
        1. 状态转为Tensor并确保正确形状
        2. Actor网络前向传播得到动作概率
        3. 创建Categorical分布对象
        4. 从分布中采样动作（探索）
        5. Critic网络评估状态价值
        6. 记录轨迹信息（状态、动作、对数概率、价值）
        
        评估模式过程：
        1. 状态转为Tensor
        2. Actor网络得到动作概率
        3. 选择概率最高的动作（贪婪）
        
        注意：训练模式记录的信息用于后续的learn()更新
        """
        # 确保状态形状正确：[1, obs_dim]
        if state_np.ndim == 1:
            state_np = state_np[None, :]  # 添加批次维度
        
        # 将numpy数组转为PyTorch Tensor，并移到正确设备
        state_tensor = torch.as_tensor(
            state_np, dtype=torch.float32, device=self.device
        )
        
        # 评估模式：不计算梯度，贪婪选择
        if evaluation_mode:
            with torch.no_grad():
                action_probs = self.actor(state_tensor)  # [1, act_dim]
                # 选择概率最高的动作
                action = torch.argmax(action_probs, dim=1).item()
            return action
        
        # 训练模式：需要计算梯度，采样动作
        with torch.enable_grad():
            # Actor网络输出动作概率
            action_probs = self.actor(state_tensor)  # [1, act_dim]
            
            # 创建Categorical分布（离散动作）
            dist = torch.distributions.Categorical(action_probs)
            
            # 从分布中采样动作（探索）
            action = dist.sample().item()
            
            # Critic网络评估状态价值
            value = self.critic(state_tensor).squeeze()  # 去掉多余维度
            
            # 记录轨迹信息（用于后续学习）
            self.states.append(state_np)
            self.actions.append(action)
            self.log_probs.append(dist.log_prob(torch.tensor([action], device=self.device)))
            self.values.append(value)  # 注意：保留梯度，不detach
            
            return action

    def step(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool):
        """
        存储单步轨迹，episode结束时触发学习
        
        参数：
            state: 当前状态（已在act()中存储）
            action: 执行的动作（已在act()中存储）
            reward: 获得的即时奖励
            next_state: 下一个状态（为接口兼容保留，未使用）
            done: 是否终止标志
        
        作用：
        1. 存储奖励和终止标志到缓冲区
        2. 当episode结束时（done=True），调用learn()进行学习
        3. 重置缓冲区为下一个episode准备
        
        注意：与DQN的step()不同，A2C的step()不立即学习，
             只在episode结束时学习（完整轨迹更新）
        """
        self.rewards.append(reward)
        self.dones.append(done)
        
        # episode结束，进行学习
        if done:
            self.learn()  # 核心学习函数
            self.reset_buffer()  # 清空缓冲区
            self.episodes += 1  # 增加episode计数

    def learn(self):
        """
        A2C核心学习算法
        
        步骤：
        1. 检查数据有效性（轨迹长度>0）
        2. 准备Tensor数据（奖励、对数概率、价值）
        3. 计算折扣回报（Monte Carlo方法，从后向前）
        4. 缩放回报到合理范围（防止loss爆炸）
        5. 计算优势函数 A(s,a) = R - V(s)
        6. 轻微缩放优势（稳定训练）
        7. 计算Critic损失（MSE，使V(s)接近真实回报）
        8. 计算Actor损失（策略梯度 + 熵正则化）
        9. 动态更新熵系数（衰减探索）
        10. 更新Critic网络（先更新，提供更准确的价值估计）
        11. 更新Actor网络（使用更新后的Critic提供的优势）
        
        数学原理：
        - Critic目标：min 𝔼[(V(s) - G)^2]  （最小二乘）
        - Actor目标：max 𝔼[logπ(a|s) * A(s,a)]  （策略梯度）
        - 优势函数：A(s,a) = G - V(s)  （状态-动作优势）
        - 熵正则化：H(π) = -Σ π(a|s)logπ(a|s)  （鼓励探索）
        
        关键技巧：
        1. 回报从后向前计算：G_t = r_t + γ * G_{t+1}
        2. 价值要detach()：防止Critic梯度影响Actor
        3. 回报缩放：CartPole奖励为+1，回报值较大，需缩放防止loss爆炸
        4. 优势轻微缩放：稳定训练，防止梯度爆炸
        """
        # 1. 检查数据有效性
        if len(self.rewards) == 0:
            return
        
        T = len(self.rewards)  # 轨迹长度
        
        # 2. 准备Tensor数据
        rewards_t = torch.tensor(self.rewards, dtype=torch.float32, device=self.device)
        log_probs_t = torch.stack(self.log_probs).squeeze(-1).to(self.device)
        values_t = torch.stack(self.values).squeeze(-1).to(self.device)
        
        # 3. 计算折扣回报（从后向前）
        returns = torch.zeros(T, dtype=torch.float32, device=self.device)
        running_return = 0.0
        
        for t in reversed(range(T)):
            running_return = rewards_t[t] + self.config.gamma * running_return
            returns[t] = running_return
        
        
        # 6. 使用原始优势函数
        advantages = returns - values_t.detach()
        
        # 7. 计算Critic损失（均方误差）
        critic_loss = nn.functional.mse_loss(values_t, returns)
        
        # 8. 计算Actor损失（策略梯度 + 熵正则化）
        # 基础策略梯度损失：-log_prob * advantage
        policy_loss = -(log_probs_t * advantages).mean()
        
        # 熵正则化：鼓励探索，防止策略过早确定
        if self.current_entropy_coef > 0:
            # 从log_probs计算熵（数值稳定方法）
            # 对于二分类CartPole：p0 = exp(log_prob), p1 = 1-p0
            probs_0 = torch.exp(log_probs_t)
            probs_1 = 1 - probs_0
            
            # 避免log(0)，添加小常数
            log_probs_0 = torch.log(probs_0 + 1e-10)
            log_probs_1 = torch.log(probs_1 + 1e-10)
            
            # 熵 H = -Σ p_i * log(p_i)
            entropy = -(probs_0 * log_probs_0 + probs_1 * log_probs_1).mean()
            
            # 减去熵项（注意：policy_loss是负值，减去熵项使loss更负=鼓励探索）
            policy_loss -= self.current_entropy_coef * entropy
        
        # 9. 动态更新熵系数（衰减探索）
        self.update_entropy_coef()
        
        # 10. 更新Critic网络
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪：防止梯度爆炸
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), 
                self.config.max_grad_norm
            )
        
        self.critic_optimizer.step()
        
        # 11. 更新Actor网络
        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        
        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), 
                self.config.max_grad_norm
            )
        
        self.actor_optimizer.step()
        
        # 更新总步数
        self.steps += T

    def update_entropy_coef(self):
        """
        动态更新熵系数，平衡探索与利用
        
        策略：
        1. 每10个episode衰减一次熵系数
        2. 按指数衰减：entropy *= decay_rate
        3. 不低于最小熵系数，确保始终有最小探索
        
        衰减原理：
        - 训练初期：熵系数大，强探索，尝试不同动作
        - 训练中期：熵系数逐渐减小，增加利用，巩固学到的策略
        - 训练后期：熵系数小，主要利用，优化策略性能
        
        调整建议：
        - 训练不稳定：降低衰减率（如0.995→0.99），更快转向利用
        - 过早收敛：提高初始熵系数（如0.05→0.1），加强探索
        - 最终性能差：提高最小熵系数（如0.001→0.01），保持一定探索
        """
        # 每10个episode衰减一次
        if self.episodes % 10 == 0:
            # 指数衰减
            self.current_entropy_coef = max(
                self.config.min_entropy,
                self.current_entropy_coef * self.config.entropy_decay
            )
            
            # 可选：调试输出
            if self.config.debug and self.episodes % 100 == 0:
                print(f"[A2C] Episode {self.episodes}, 当前熵系数: {self.current_entropy_coef:.4f}")

    def save(self, path: str):
        """
        保存模型到文件
        
        参数：
            path: 保存路径，如"models/cartpole_a2c.torch"
        
        保存内容：
        1. actor_state_dict: Actor网络权重
        2. critic_state_dict: Critic网络权重
        3. actor_optimizer_state_dict: Actor优化器状态
        4. critic_optimizer_state_dict: Critic优化器状态
        5. config: 配置参数字典
        6. steps: 总步数
        7. episodes: 总episode数
        8. current_entropy_coef: 当前熵系数
        
        注意：保存完整训练状态，便于恢复训练
        """
        torch.save({
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "config": self.config.__dict__,
            "steps": self.steps,
            "episodes": self.episodes,
            "current_entropy_coef": self.current_entropy_coef,
        }, path)
        
        print(f"[A2C] 模型已保存到: {path}")

    def load(self, path: str):
        """
        从文件加载模型
        
        参数：
            path: 模型文件路径
        
        加载内容：
        1. 网络权重：恢复Actor和Critic网络
        2. 优化器状态：恢复训练时的优化器状态（包括动量等）
        3. 配置参数：可参考但不强制使用（保持当前配置）
        4. 训练状态：步数、episode数、当前熵系数
        
        注意：加载后会覆盖当前智能体的状态
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        # 加载网络权重
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        
        # 加载优化器状态（如果存在）
        if "actor_optimizer_state_dict" in checkpoint:
            self.actor_optimizer.load_state_dict(
                checkpoint["actor_optimizer_state_dict"]
            )
        if "critic_optimizer_state_dict" in checkpoint:
            self.critic_optimizer.load_state_dict(
                checkpoint["critic_optimizer_state_dict"]
            )
        
        # 加载训练状态
        if "steps" in checkpoint:
            self.steps = checkpoint["steps"]
        if "episodes" in checkpoint:
            self.episodes = checkpoint["episodes"]
        if "current_entropy_coef" in checkpoint:
            self.current_entropy_coef = checkpoint["current_entropy_coef"]
        
        print(f"[A2C] 模型已从 {path} 加载")
        print(f"[A2C] 恢复状态: {self.steps}步, {self.episodes}个episode")
        print(f"[A2C] 当前熵系数: {self.current_entropy_coef:.4f}")


# ============================================================================
# 预期训练结果与调参指南
# ============================================================================
"""
CartPole-v1环境下的预期表现及调参指南：

1. 训练阶段划分：
   --------------------------------------------
   | 阶段       | Episode范围 | 预期平均奖励 | 调参重点           |
   |------------|-------------|--------------|-------------------|
   | 初期探索   | 0-100       | 20-40        | 高熵系数(0.05-0.1)|
   | 学习阶段   | 100-500     | 40-150       | 适中学习率(3e-4)  |
   | 提升阶段   | 500-1000    | 150-300      | 降低熵系数        |
   | 收敛阶段   | 1000+       | 300-500      | 低学习率，低熵    |
   --------------------------------------------

2. 常见问题及解决方案：
   
   a) 训练分数低（<50）且不提升：
      - 可能原因：学习率太高导致震荡
      - 解决方案：降低actor_lr和critic_lr到1e-4
      - 检查：Critic loss是否稳定下降
   
   b) 训练分数波动大（如10-200）：
      - 可能原因：熵系数太小，探索不足
      - 解决方案：提高初始熵系数到0.1，降低衰减率
      - 检查：动作概率是否过早偏向某动作（如>0.9）
   
   c) 训练分数卡在中等水平（100-200）：
      - 可能原因：熵衰减太快，过早停止探索
      - 解决方案：提高min_entropy到0.01，降低entropy_decay到0.995
      - 检查：当前熵系数是否接近最小值
   
   d) Critic loss爆炸或为NaN：
      - 可能原因：回报未缩放，梯度爆炸
      - 解决方案：确保returns_scaled = returns / 100.0
      - 检查：增加梯度裁剪阈值max_grad_norm到1.0

3. 超参数调整策略：
   
   a) 学习率调整：
      - 初始建议：actor_lr=3e-4, critic_lr=3e-4
      - 如果训练稳定但慢：提高到5e-4
      - 如果训练震荡：降低到1e-4
   
   b) 熵系数调整：
      - 初始建议：entropy_coef=0.05, decay=0.99, min=0.001
      - 如果探索不足：提高到0.1，decay=0.995
      - 如果利用不足：降低到0.01，decay=0.98
   
   c) 其他参数：
      - gamma：通常固定0.99，不需要调整
      - max_grad_norm：0.5适合大多数情况，如果梯度爆炸提高到1.0

4. 评估模式表现：
   - 训练时：平均奖励反映探索程度
   - 评估时：平均奖励反映策略质量
   - 正常情况：评估分数 > 训练分数（因为贪婪选择）
   - 目标：评估分数接近500（完美），训练分数稳步提升
"""

# ============================================================================
# 测试代码
# ============================================================================
if __name__ == "__main__":
    import gymnasium as gym
    
    # 快速测试代码
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    
    # 创建A2C智能体
    config = A2CConfig(debug=True)
    agent = A2CAgent(obs_dim, act_dim, config)
    
    # 测试一个episode
    state, _ = env.reset()
    state = np.reshape(state, (1, obs_dim))
    done = False
    total_reward = 0
    
    while not done:
        action = agent.act(state, evaluation_mode=False)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = np.reshape(next_state, (1, obs_dim))
        
        agent.step(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
    
    print(f"\n测试完成:")
    print(f"  - Episode奖励: {total_reward}")
    print(f"  - 总步数: {agent.steps}")
    print(f"  - 当前熵系数: {agent.current_entropy_coef:.4f}")
    
    env.close()

