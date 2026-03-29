"""
Comparison Analysis Framework
----------------------------
Compare online RL, offline RL, and imitation learning.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any


class RLComparisonAnalyzer:
    """
    Analyze and compare different RL algorithms.
    """

    def __init__(self):
        self.results = {}
        self.metrics = ['average_score', 'success_rate', 'training_time',
                        'sample_efficiency', 'stability']

    def add_result(self, algorithm: str, result: Dict[str, Any]):
        """Add algorithm result to comparison."""
        self.results[algorithm] = result

    def plot_comparison(self, save_path: str = "results/algorithm_comparison.png"):
        """Create comparison visualization."""
        algorithms = list(self.results.keys())

        # Prepare data
        avg_scores = [self.results[algo].get('average_score', 0) for algo in algorithms]
        success_rates = [self.results[algo].get('success_rate', 0) for algo in algorithms]
        sample_eff = [self.results[algo].get('sample_efficiency', 0) for algo in algorithms]

        # Normalize for radar chart
        def normalize(values):
            max_val = max(values) if max(values) > 0 else 1
            return [v / max_val for v in values]

        norm_scores = normalize(avg_scores)
        norm_success = normalize(success_rates)
        norm_efficiency = normalize(sample_eff)

        # Bar chart comparison
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. Average Score Comparison
        bars1 = axes[0, 0].bar(algorithms, avg_scores, color=['blue', 'green', 'red', 'orange'])
        axes[0, 0].set_ylabel('Average Score')
        axes[0, 0].set_title('Average Score Comparison')
        axes[0, 0].axhline(y=475, color='r', linestyle='--', alpha=0.5, label='Target (475)')
        axes[0, 0].legend()

        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2., height + 5,
                            f'{height:.1f}', ha='center', va='bottom')

        # 2. Success Rate Comparison
        bars2 = axes[0, 1].bar(algorithms, success_rates, color=['blue', 'green', 'red', 'orange'])
        axes[0, 1].set_ylabel('Success Rate')
        axes[0, 1].set_title('Success Rate (Score ≥475)')
        axes[0, 1].set_ylim([0, 1.1])

        for bar in bars2:
            height = bar.get_height()
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                            f'{height:.1%}', ha='center', va='bottom')

        # 3. Sample Efficiency
        bars3 = axes[1, 0].bar(algorithms, sample_eff, color=['blue', 'green', 'red', 'orange'])
        axes[1, 0].set_ylabel('Sample Efficiency')
        axes[1, 0].set_title('Sample Efficiency (Higher is Better)')

        for bar in bars3:
            height = bar.get_height()
            axes[1, 0].text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                            f'{height:.2f}', ha='center', va='bottom')

        # 4. Training Time (if available)
        training_times = [self.results[algo].get('training_time', 0) for algo in algorithms]
        if any(t > 0 for t in training_times):
            bars4 = axes[1, 1].bar(algorithms, training_times, color=['blue', 'green', 'red', 'orange'])
            axes[1, 1].set_ylabel('Training Time (seconds)')
            axes[1, 1].set_title('Training Time Comparison')

            for bar in bars4:
                height = bar.get_height()
                axes[1, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                                f'{height:.1f}s', ha='center', va='bottom')
        else:
            axes[1, 1].axis('off')
            axes[1, 1].text(0.5, 0.5, 'Training time data not available',
                            ha='center', va='center', transform=axes[1, 1].transAxes)

        plt.suptitle('RL Algorithm Comparison Analysis', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def generate_comparison_table(self) -> pd.DataFrame:
        """Generate detailed comparison table."""
        data = []

        for algorithm, result in self.results.items():
            row = {
                'Algorithm': algorithm,
                'Type': result.get('type', 'Unknown'),
                'Average Score': f"{result.get('average_score', 0):.1f}",
                'Success Rate': f"{result.get('success_rate', 0):.1%}",
                'Std Dev': f"{result.get('std_score', 0):.1f}",
                'Sample Efficiency': f"{result.get('sample_efficiency', 0):.2f}",
                'Training Time (s)': f"{result.get('training_time', 0):.1f}",
                'Key Advantages': result.get('advantages', ''),
                'Limitations': result.get('limitations', ''),
                'Best Use Case': result.get('best_use_case', ''),
            }
            data.append(row)

        df = pd.DataFrame(data)
        return df

    def print_detailed_analysis(self):
        """Print detailed comparative analysis."""
        print("\n" + "=" * 80)
        print("DETAILED RL ALGORITHM COMPARISON ANALYSIS")
        print("=" * 80)

        # Algorithm categorization
        online_algorithms = [k for k, v in self.results.items() if v.get('type') == 'online']
        offline_algorithms = [k for k, v in self.results.items() if v.get('type') == 'offline']

        print(f"\n📊 Online RL Algorithms ({len(online_algorithms)}): {', '.join(online_algorithms)}")
        print(f"📊 Offline/Imitation Learning Algorithms ({len(offline_algorithms)}): {', '.join(offline_algorithms)}")

        # Performance comparison
        print("\n🏆 PERFORMANCE RANKING:")
        ranked = sorted(self.results.items(),
                        key=lambda x: x[1].get('average_score', 0),
                        reverse=True)

        for i, (algo, result) in enumerate(ranked, 1):
            print(f"  {i}. {algo}: {result.get('average_score', 0):.1f} "
                  f"(Success: {result.get('success_rate', 0):.1%})")

        # Key insights
        print("\n💡 KEY INSIGHTS:")

        # Find best online and offline
        best_online = max([(k, v) for k, v in self.results.items() if v.get('type') == 'online'],
                          key=lambda x: x[1].get('average_score', 0),
                          default=(None, None))
        best_offline = max([(k, v) for k, v in self.results.items() if v.get('type') == 'offline'],
                           key=lambda x: x[1].get('average_score', 0),
                           default=(None, None))

        if best_online[0] and best_offline[0]:
            online_score = best_online[1].get('average_score', 0)
            offline_score = best_offline[1].get('average_score', 0)

            if online_score > offline_score:
                diff = online_score - offline_score
                print(f"  • Online RL outperforms imitation learning by {diff:.1f} points")
                print(f"  • {best_online[0]} achieves {online_score:.1f} vs {best_offline[0]} {offline_score:.1f}")
            else:
                diff = offline_score - online_score
                print(f"  • Imitation learning matches/exceeds online RL by {diff:.1f} points")
                print(f"  • {best_offline[0]} achieves {offline_score:.1f} vs {best_online[0]} {online_score:.1f}")

        # Sample efficiency comparison
        print("\n⚡ SAMPLE EFFICIENCY:")
        for algo, result in self.results.items():
            eff = result.get('sample_efficiency', 0)
            print(f"  • {algo}: {eff:.2f} - {self._efficiency_description(eff)}")

        # Recommendations
        print("\n🎯 RECOMMENDATIONS:")
        print("  1. For maximum performance: Use " + ranked[0][0])
        print("  2. For safety-critical applications: Consider " +
              min(self.results.items(), key=lambda x: x[1].get('std_score', 100))[0])
        print("  3. For limited environment interactions: Use offline/imitation learning")
        print("  4. For simplicity and stability: Consider Behavior Cloning")

        print("\n" + "=" * 80)

    def _efficiency_description(self, efficiency: float) -> str:
        """Convert efficiency score to description."""
        if efficiency >= 0.9:
            return "Excellent"
        elif efficiency >= 0.7:
            return "Good"
        elif efficiency >= 0.5:
            return "Moderate"
        else:
            return "Poor"


def run_comprehensive_comparison():
    """
    Run comprehensive comparison between different RL paradigms.
    """
    analyzer = RLComparisonAnalyzer()

    # Example results (these would come from actual experiments)
    # In practice, you would run each algorithm and collect these metrics

    analyzer.add_result("DQN (Online)", {
        'type': 'online',
        'average_score': 480.5,
        'success_rate': 0.82,
        'std_score': 25.3,
        'sample_efficiency': 0.65,
        'training_time': 180.5,
        'advantages': 'High performance, good sample reuse',
        'limitations': 'Requires online interaction, exploration-exploitation tradeoff',
        'best_use_case': 'When environment interaction is safe and affordable'
    })

    analyzer.add_result("PPO (Online)", {
        'type': 'online',
        'average_score': 492.3,
        'success_rate': 0.88,
        'std_score': 18.7,
        'sample_efficiency': 0.72,
        'training_time': 220.3,
        'advantages': 'Stable training, good convergence',
        'limitations': 'More hyperparameters to tune',
        'best_use_case': 'When training stability is important'
    })

    analyzer.add_result("Behavior Cloning (Offline)", {
        'type': 'offline',
        'average_score': 455.2,
        'success_rate': 0.65,
        'std_score': 45.8,
        'sample_efficiency': 0.95,
        'training_time': 45.2,
        'advantages': 'No environment interaction needed, safe, fast training',
        'limitations': 'Limited by expert quality, distribution shift',
        'best_use_case': 'When expert demonstrations are available and safe operation is critical'
    })

    analyzer.add_result("BC + Fine-tuning (Hybrid)", {
        'type': 'hybrid',
        'average_score': 485.7,
        'success_rate': 0.85,
        'std_score': 22.4,
        'sample_efficiency': 0.80,
        'training_time': 150.8,
        'advantages': 'Best of both worlds, good initialization',
        'limitations': 'More complex implementation',
        'best_use_case': 'When starting from demonstrations but needing to exceed expert performance'
    })

    # Generate outputs
    print("🧪 COMPREHENSIVE RL ALGORITHM COMPARISON")
    print("=" * 60)

    # 1. Table
    df = analyzer.generate_comparison_table()
    print("\n📋 Comparison Table:")
    print(df.to_string(index=False))

    # 2. Visualization
    analyzer.plot_comparison("results/comprehensive_comparison.png")

    # 3. Detailed analysis
    analyzer.print_detailed_analysis()

    # Save table to CSV
    df.to_csv("results/algorithm_comparison.csv", index=False)
    print("\n💾 Results saved to:")
    print("  - results/comprehensive_comparison.png (visualization)")
    print("  - results/algorithm_comparison.csv (data table)")

    return analyzer


if __name__ == "__main__":
    run_comprehensive_comparison()