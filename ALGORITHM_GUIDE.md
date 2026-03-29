# 强化学习算法快速指南

## 📁 代码与模型位置

| 算法 | 代码文件 | 模型文件 |
|------|---------|---------|
| DQN | `agents/cartpole_dqn.py` | `models/cartpole_dqn.torch` |
| PPO | `agents/cartpole_ppo.py` | `models/cartpole_ppo.torch` |
| A2C | `agents/A2C.py` | `models/cartpole_a2c.torch` |
| 离线学习 | `agents/offline_train.py` | - |

统一训练/评估入口：`train.py`

---

## 🚀 训练命令

```bash
# 训练 DQN
python train.py --algorithm dqn --episodes 600

# 训练 PPO
python train.py --algorithm ppo --episodes 500

# 训练 A2C
python train.py --algorithm a2c --episodes 500
```

---

## 📊 评估命令（打印分数）

```bash
# 评估 DQN（打印分数）
python train.py --evaluate --algorithm dqn --eval-episodes 100

# 评估 PPO（打印分数）
python train.py --evaluate --algorithm ppo --eval-episodes 100

# 评估 A2C（打印分数）
python train.py --evaluate --algorithm a2c --eval-episodes 100
```

带可视化渲染：
```bash
python train.py --evaluate --algorithm ppo --eval-episodes 10 --render
```

---

## ⚡ 一键测试所有算法

```bash
cd Final_Project
python train.py --evaluate --algorithm dqn --eval-episodes 20
python train.py --evaluate --algorithm ppo --eval-episodes 20
python train.py --evaluate --algorithm a2c --eval-episodes 20
```

---

##  离线学习（行为克隆）

先训练在线模型，再运行离线训练（自动完成：收集数据 → 行为克隆 → 评估）

```bash
# 1. 训练在线模型（作为专家）
python train.py --algorithm ppo --episodes 500

# 2. 离线训练 
python agents/offline_train.py --algorithm ppo

# 测试所有算法
python agents/offline_train.py --algorithm all 
```

支持算法: `dqn`, `ppo`, `a2c`, `all`
