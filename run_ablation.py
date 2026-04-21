import subprocess
import sys
import os
import re
from datetime import datetime
import numpy as np

import json
from typing import List, Dict, Any, Tuple
from pathlib import Path

def extract_metrics(output_lines):
    """仅仅提取所需的结果：F1-Score, Recall 和 PRAUC"""
    metrics = {}
    in_test_results = False
    
    for line in output_lines:
        # Check if we're in the FINAL TEST RESULTS section
        if "FINAL TEST RESULTS" in line:
            in_test_results = True
            continue
        
        # 只在 FINAL TEST RESULTS 里面提取数据
        if in_test_results:
            # 提取 F1-Score
            if "F1-Score (Illicit):" in line:
                match = re.search(r'F1-Score \(Illicit\):\s+([\d.]+)', line)
                if match:
                    metrics['f1_score'] = float(match.group(1))
            
            # 提取 recall
            if "recall (Illicit):" in line:
                match = re.search(r'recall \(Illicit\):\s+([\d.]+)', line)
                if match:
                    metrics['recall'] = float(match.group(1))
            
            # 提取 PRAUC
            if "PRAUC:" in line:
                match = re.search(r'PRAUC:\s+([\d.]+)', line)
                if match:
                    metrics['prauc'] = float(match.group(1))
                    
    return metrics


def load_epoch_records(metrics_path: Path) -> List[Dict[str, Any]]:
    """加载 epoch_metrics.jsonl 文件"""
    records: List[Dict[str, Any]] = []
    if not metrics_path.exists():
        return records
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except:
            continue
    return records


def best_epoch_by_metric(records: List[Dict[str, Any]], metric_key: str, mode: str) -> Tuple[int, float, int]:
    """根据指标选择最佳 epoch"""
    if not records:
        raise ValueError("No epoch records")
    valid = [r for r in records if metric_key in r and r[metric_key] is not None]
    if not valid:
        raise ValueError(f"No records contain {metric_key!r}")
    if mode == "max":
        best_val = max(float(r[metric_key]) for r in valid)
        candidates = [r for r in valid if float(r[metric_key]) == best_val]
        pick = min(candidates, key=lambda r: int(r["epoch"]))
    elif mode == "min":
        best_val = min(float(r[metric_key]) for r in valid)
        candidates = [r for r in valid if float(r[metric_key]) == best_val]
        pick = min(candidates, key=lambda r: int(r["epoch"]))
    else:
        raise ValueError(f"mode must be max or min, got {mode!r}")
    return int(pick["epoch"]), float(pick[metric_key]), int(pick["global_step"])


def resolve_checkpoint(run_dir: Path, epoch: int) -> Path:
    """定位指定的 checkpoint 文件"""
    ckpt_dir = run_dir / "checkpoints"
    pattern = f"epoch={epoch}-*.ckpt"
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        pattern = f"epoch={epoch}.ckpt"
        matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No checkpoint matching {ckpt_dir}/{pattern}")
    return matches[0]


def extract_output_dir(output_lines: List[str]) -> str:
    """从标准输出中提取 Hydra 的输出目录"""
    for line in output_lines:
        # 去除 ANSI 转义序列
        clean_line = re.sub(r'\x1b\[[0-9;]*m', '', line)
        if "Outputs will be saved to:" in clean_line:
            return clean_line.split("Outputs will be saved to:")[-1].strip()
    return ""


def _run_single(base_cmd, cmd_args, algo_name, seed, ablation_mode=None):
    """运行单次实验：先训练，再选最佳 Epoch，最后测试"""
    label = f"{algo_name} seed={seed}"
    if ablation_mode:
        label += f" ablation={ablation_mode}"

    # --- 第一阶段：训练 ---
    print(f"  → [Train] 开始运行: {label}")
    train_args = cmd_args + [
        "experiment.tasks=[training]",
        "experiment.training.checkpointing.save_top_k=-1",
        "experiment.training.checkpointing.every_n_epochs=1",
        "experiment.validation.test_during_training=false",
    ]
    
    try:
        process = subprocess.Popen(
            base_cmd + train_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True
        )
        output_lines_train = []
        for line in process.stdout:
            output_lines_train.append(line.rstrip('\n\r'))
        
        process.wait()
        
        output_dir_str = extract_output_dir(output_lines_train)
        if not output_dir_str:
            print(f"  ✗ [Train] 无法解析输出目录: {label}")
            return ablation_mode, None
        
        output_dir = Path(output_dir_str)
        
        # --- 第二阶段：筛选最佳指标 ---
        metrics_path = output_dir / "epoch_metrics.jsonl"
        records = load_epoch_records(metrics_path)
        epoch, val_prauc, _ = best_epoch_by_metric(records, "validation/prauc", "max")
        best_ckpt = resolve_checkpoint(output_dir, epoch)
        print(f"  ✓ [Select] 最佳轮次: {epoch} (val/prauc={val_prauc:.4f})")

        # --- 第三阶段：针对最佳轮次进行测试 ---
        print(f"  → [Test] 评估最佳轮次: {label} (Epoch {epoch})")
        # 注意：load 参数如果包含空格或特殊字符，加上引号保护
        ckpt_str = str(best_ckpt).replace("'", "\\'")
        test_args = cmd_args + [
            "experiment.tasks=[test]",
            f"load='{ckpt_str}'",
        ]
        
        process_test = subprocess.Popen(
            base_cmd + test_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True
        )
        output_lines_test = []
        for line in process_test.stdout:
            output_lines_test.append(line.rstrip('\n\r'))
        
        process_test.wait()
        metrics = extract_metrics(output_lines_test)
        
        if metrics:
            print(f"  ✓ [Finish] 运行完成: {label} -> F1={metrics.get('f1_score')}, PRAUC={metrics.get('prauc')}")
            return ablation_mode, metrics
        else:
            print(f"  ✗ [Test] 未抓取到测试指标: {label}")
            return ablation_mode, None

    except Exception as e:
        print(f"  ✗ [Error] 运行报错: {label}: {e}")
        return ablation_mode, None
    except KeyboardInterrupt:
        print("\n检测到用户中断。退出中...")
        sys.exit(1)


def _run_seed(base_cmd, sabin_ablation_modes, seed):
    """运行单个 seed 下的所有 mode 并收集返回字典"""
    print(f"\n  [Seed {seed}] 进入队列, modes: {sabin_ablation_modes}")
    seed_results = {}
    for mode in sabin_ablation_modes:
        cmd_args = [
            f"+name=SABIN_{mode}_seed{seed}",
            f"algorithm=sabin",
            f"seed={seed}",
            f"wandb.mode=offline",
            f"dataset=elliptic_robust",
            f"algorithm.model.ablation_mode={mode}",
            f"experiment.training.max_epochs=50",
        ]
        ret_mode, metrics = _run_single(
            base_cmd,
            cmd_args=cmd_args,
            algo_name="SABIN",
            seed=seed,
            ablation_mode=mode,
        )
        if metrics:
            seed_results[ret_mode] = metrics
    
    print(f"  ✓ [Seed {seed}] 该种子下全部实验已跑完。")
    return seed, seed_results


def run_experiments():
    # seeds = [42, 123, 1024, 2024, 8888]
    seeds = [42, 123, 1024, 2024, 8888]
    # SABIN 消融模式
    sabin_ablation_modes = [
        "no_evi",
        "no_attn",
        "no_dual",
        "no_res",
        "full",
    ]

    base_cmd = [sys.executable, "main.py"]
    output_file = "ablation_metrics-all.txt"

    print(f"\n{'='*50}")
    print(f"开始 SABIN Ablation Experiments (自动捕获特征并计算 mean±std)")
    print(f"Modes: {sabin_ablation_modes}")
    print(f"Seeds: {seeds}  (无并行，串行执行)")
    print(f"{'='*50}\n")

    # 外层结果字典：用于在主线程中收集每个 seed 的结果
    # 结构格式: all_results[mode][seed] = metrics_dict
    all_results = {mode: {} for mode in sabin_ablation_modes}

    # ── 串行跑各个 seed（无任何并行/多线程） ──
    for seed in seeds:
        try:
            _, seed_results = _run_seed(base_cmd, sabin_ablation_modes, seed)
            for mode, metrics in seed_results.items():
                all_results[mode][seed] = metrics
        except Exception as exc:
            print(f"  ✗ Seed {seed} 运行出现异常: {exc}")

    # ── 等所有线程都跑完后，在主线程统一串行计算并写入文件 ──
    # 这样从根源上消除了多线程写入造成的乱码问题，也无需加锁
    print(f"\n{'='*50}")
    print("开始计算最终统计数据并存入文本 (Means ± Std)...")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"SABIN Ablation Experiment Metrics (Aggregated)\n")
        f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Ablation modes: {sabin_ablation_modes}\n")
        f.write(f"{'='*60}\n\n")

        # 写入逐个种子的基础数据以供备查
        f.write("--- 详细单个种子实验数据 ---\n")
        for mode in sabin_ablation_modes:
            for seed in seeds:
                if seed in all_results[mode]:
                    metrics = all_results[mode][seed]
                    f.write(f"[Mode: {mode}, Seed: {seed}]\n")
                    f.write(f"  F1-Score: {metrics.get('f1_score', 'N/A')}\n")
                    f.write(f"  Recall:   {metrics.get('recall', 'N/A')}\n")
                    f.write(f"  PRAUC:    {metrics.get('prauc', 'N/A')}\n")
            f.write("\n")

        # 核心需求：计算均值与标准差
        f.write("\n" + "="*70 + "\n")
        f.write("--- 最终聚合统计结果 (Mean ± Std) ---\n")
        # 生成表格的对齐头部
        f.write(f"{'Mode':<15} | {'F1-Score':<18} | {'Recall':<18} | {'PRAUC':<18}\n")
        f.write("-" * 75 + "\n")
        
        for mode in sabin_ablation_modes:
            # 将该 mode 的 5 个 seed 值组成一个列表
            f1_list = [all_results[mode][s]['f1_score'] for s in seeds if s in all_results[mode] and 'f1_score' in all_results[mode][s]]
            recall_list = [all_results[mode][s]['recall'] for s in seeds if s in all_results[mode] and 'recall' in all_results[mode][s]]
            prauc_list = [all_results[mode][s]['prauc'] for s in seeds if s in all_results[mode] and 'prauc' in all_results[mode][s]]
            
            # 使用 numpy 计算 mean 和 std，并格式化带 4 位小数
            f1_str = f"{np.mean(f1_list):.4f}±{np.std(f1_list):.4f}" if f1_list else "N/A"
            recall_str = f"{np.mean(recall_list):.4f}±{np.std(recall_list):.4f}" if recall_list else "N/A"
            prauc_str = f"{np.mean(prauc_list):.4f}±{np.std(prauc_list):.4f}" if prauc_list else "N/A"
            
            f.write(f"{mode:<15} | {f1_str:<18} | {recall_str:<18} | {prauc_str:<18}\n")
            
    print(f"数据统计与写入彻底完成！请查看: {output_file}")


if __name__ == "__main__":
    run_experiments()
