"""
SABIN 参数敏感性分析实验 (run_sensitivity.py)
==============================================
测试不同超参数设置对模型性能的影响。

参数组:
  1. hidden_dim: 32, 64, 128, 256
  2. num_heads:  1, 2, 4, 8
  3. max_len:    20, 25, 30, 35

每组实验固定其他参数为默认值，仅变化待测参数。
种子固定为 42。

用法:
  python run_sensitivity.py                          # 运行全部参数组
  python run_sensitivity.py --groups hidden_dim       # 只测 hidden_dim
  python run_sensitivity.py --groups num_heads max_len # 测两组
"""

import subprocess
import sys
import re
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from collections import OrderedDict


# =====================================================================
#   指标提取 (复用 run_abulation.py 的逻辑)
# =====================================================================

def extract_metrics(output_lines):
    """Extract model parameters, inference time, GPU memory, and test results from output"""
    metrics = {}
    in_test_results = False
    
    for line in output_lines:
        if "FINAL TEST RESULTS" in line:
            in_test_results = True
            continue
        
        if "Model Parameters:" in line:
            match = re.search(r'Total=(\d+),\s*Trainable=(\d+)', line)
            if match:
                metrics['model_params_total'] = match.group(1)
                metrics['model_params_trainable'] = match.group(2)
        
        if "Inference Time:" in line:
            match = re.search(r'Inference Time:\s+([\d.]+)\s+ms', line)
            if match:
                metrics['inference_time_ms'] = match.group(1)
        
        if "Peak GPU Memory:" in line:
            match = re.search(r'Peak GPU Memory:\s+([\d.]+)\s+MB', line)
            if match:
                metrics['peak_gpu_memory_mb'] = match.group(1)
        
        if in_test_results:
            if "F1-Score (Illicit):" in line:
                match = re.search(r'F1-Score \(Illicit\):\s+([\d.]+)', line)
                if match:
                    metrics['f1_score'] = match.group(1)
            
            if "recall (Illicit):" in line:
                match = re.search(r'recall \(Illicit\):\s+([\d.]+)', line)
                if match:
                    metrics['recall'] = match.group(1)
            
            if "Precision (Illicit):" in line:
                match = re.search(r'Precision \(Illicit\):\s+([\d.]+)', line)
                if match:
                    metrics['precision'] = match.group(1)
            
            if "Accuracy:" in line:
                match = re.search(r'Accuracy:\s+([\d.]+)', line)
                if match:
                    metrics['accuracy'] = match.group(1)
            
            if "AUROC:" in line:
                match = re.search(r'AUROC:\s+([\d.]+)', line)
                if match:
                    metrics['auroc'] = match.group(1)
            
            if "PRAUC:" in line:
                match = re.search(r'PRAUC:\s+([\d.]+)', line)
                if match:
                    metrics['prauc'] = match.group(1)

        if "final_test/inference_time_ms_per_1k" in line:
            match = re.search(r'final_test/inference_time_ms_per_1k\s+([\d.]+)', line)
            if match and 'inference_time_ms' not in metrics:
                metrics['inference_time_ms'] = match.group(1)
        
        if "final_test/peak_gpu_memory_mb" in line:
            match = re.search(r'final_test/peak_gpu_memory_mb\s+([\d.]+)', line)
            if match and 'peak_gpu_memory_mb' not in metrics:
                metrics['peak_gpu_memory_mb'] = match.group(1)
    
    return metrics


# =====================================================================
#   参数敏感性分析定义
# =====================================================================

# 默认基线值 (与 sabin.yaml 保持一致)
DEFAULTS = {
    "hidden_dim": 128,
    "num_heads": 2,
    "max_len": 25,
}

# A100 并发数: 同时跑多少个 seed 实验 (可通过 --parallel 覆盖)
# A100 80GB 建议 3-5; 40GB 建议 2-3
CUDA_MAX_PARALLEL = 3

# 文件写入锁 —— 保证多线程并发写结果文件时不混乱
_file_lock = threading.Lock()

# 每组待测参数及其候选值
SENSITIVITY_GROUPS = OrderedDict({
    "hidden_dim": {
        "param_key": "algorithm.model.hidden_dim",
        "values": [32, 64, 128, 256],
        "desc": "隐藏层维度",
    },
    "num_heads": {
        "param_key": "algorithm.model.num_heads",
        "values": [1, 2, 4, 8],
        "desc": "注意力头数",
    },
    "max_len": {
        "param_key": "algorithm.model.max_len",
        "values": [35],  # 20, 25, 30 已计算完毕
        "desc": "最大序列长度",
    },
})


# =====================================================================
#   运行与记录
# =====================================================================

def write_metrics_to_file(output_file, param_name, param_value, seed, metrics):
    """Write extracted metrics to file (线程安全)"""
    with _file_lock:  # 并发写入保护
        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Parameter: {param_name} = {param_value}, Seed: {seed}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'-'*60}\n")
            
            if 'model_params_total' in metrics:
                f.write(f"Model Parameters: Total={metrics['model_params_total']}, Trainable={metrics['model_params_trainable']}\n")
            
            if 'inference_time_ms' in metrics:
                f.write(f"Inference Time: {metrics['inference_time_ms']} ms / 1k subgraphs\n")
            
            if 'peak_gpu_memory_mb' in metrics:
                f.write(f"Peak GPU Memory: {metrics['peak_gpu_memory_mb']} MB\n")
            
            if any(key in metrics for key in ['f1_score', 'recall', 'precision', 'accuracy', 'auroc', 'prauc']):
                f.write(f"\nFINAL TEST RESULTS:\n")
                for key, label in [
                    ('f1_score', 'F1-Score (Illicit)'),
                    ('recall', 'recall (Illicit)'),
                    ('precision', 'Precision (Illicit)'),
                    ('accuracy', 'Accuracy'),
                    ('auroc', 'AUROC'),
                    ('prauc', 'PRAUC'),
                ]:
                    if key in metrics:
                        f.write(f"  {label}: {metrics[key]}\n")
            
            f.write(f"{'='*60}\n\n")


def _run_single(base_cmd, cmd_args, output_file, param_name, param_value, seed):
    """运行单次实验"""
    label = f"{param_name}={param_value} seed={seed}"
    print(f"  → Running {label}")

    cmd = base_cmd + cmd_args
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True
        )
        output_lines = []
        for line in process.stdout:
            print(line, end='')
            output_lines.append(line.rstrip('\n\r'))
        
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, cmd)
        
        metrics = extract_metrics(output_lines)
        if metrics:
            write_metrics_to_file(output_file, param_name, param_value, seed, metrics)
            print(f"  ✓ Metrics saved to {output_file}")
        
        print(f"  ✓ Finished {label}\n")
        return metrics
    except subprocess.CalledProcessError as e:
        print(f"  ✗ Error: {label}: {e}\n")
        return None
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting...")
        sys.exit(1)


def print_group_summary(group_name, group_desc, results):
    """打印单组参数的结果汇总表"""
    print(f"\n{'─'*70}")
    print(f"  {group_desc} ({group_name}) 敏感性分析结果")
    print(f"{'─'*70}")
    
    header = f"  {'Value':>8} │ {'F1':>8} {'Recall':>8} {'Prec':>8} {'PRAUC':>8} {'Params':>10}"
    print(header)
    print(f"  {'─'*8}─┼{'─'*50}")
    
    for value, metrics in results:
        if metrics is None:
            print(f"  {str(value):>8} │ {'FAILED':>8}")
            continue
        f1 = metrics.get('f1_score', '-')
        rec = metrics.get('recall', '-')
        prec = metrics.get('precision', '-')
        prauc = metrics.get('prauc', '-')
        params = metrics.get('model_params_trainable', '-')
        print(f"  {str(value):>8} │ {f1:>8} {rec:>8} {prec:>8} {prauc:>8} {params:>10}")
    
    print(f"{'─'*70}\n")


# =====================================================================
#   主函数
# =====================================================================

def _run_single_seed(base_cmd, cmd_args, output_file, group_name, val, seed):
    """运行单个种子实验的包装函数（供并行调用）"""
    print(f"\n  [Seed {seed}] → {group_name}={val}")
    metrics = _run_single(base_cmd, cmd_args, output_file, group_name, val, seed)
    return seed, metrics


def run_sensitivity(groups_to_run, max_parallel=None):
    seeds = [42, 123, 1024, 2024, 8888]
    base_cmd = [sys.executable, "main.py"]
    output_file = "sensitivity_metrics.txt"
    workers = max_parallel if max_parallel is not None else CUDA_MAX_PARALLEL

    # 初始化输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"SABIN Parameter Sensitivity Analysis (Multi-Seed Parallel)\n")
        f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Defaults: {DEFAULTS}\n")
        f.write(f"Groups: {groups_to_run}\n")
        f.write(f"Parallel workers: {workers}\n")
        f.write(f"{'='*60}\n\n")

    all_group_results = {}

    for group_name in groups_to_run:
        group = SENSITIVITY_GROUPS[group_name]
        param_key = group["param_key"]
        values = group["values"]
        desc = group["desc"]

        print(f"\n{'='*50}")
        print(f"  参数敏感性分析: {desc} ({group_name})")
        print(f"  候选值: {values}")
        print(f"  Seeds: {seeds}  (并行度: {workers})")
        print(f"  其他参数固定为默认值: {DEFAULTS}")
        print(f"{'='*50}\n")

        # 写入分组标记
        with _file_lock:
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'#'*60}\n")
                f.write(f"# 参数组: {desc} ({group_name})\n")
                f.write(f"# 候选值: {values}\n")
                f.write(f"{'#'*60}\n")

        group_final_results = []
        for val in values:
            print(f"\n  --- {group_name} = {val}  (并行跑 {len(seeds)} 个种子, 最多 {workers} 并发) ---")

            # ── 并行提交所有种子 ──
            seed_metrics_list = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_seed = {}
                for seed in seeds:
                    cmd_args = [
                        f"+name=SABIN_sens_{group_name}_{val}_seed{seed}",
                        f"algorithm=sabin",
                        f"seed={seed}",
                        f"wandb.mode=offline",
                        f"dataset=elliptic_robust",
                        f"{param_key}={val}",
                    ]
                    fut = executor.submit(
                        _run_single_seed,
                        base_cmd, cmd_args, output_file, group_name, val, seed
                    )
                    future_to_seed[fut] = seed

                # 按完成顺序收集结果
                for fut in as_completed(future_to_seed):
                    seed = future_to_seed[fut]
                    try:
                        _, metrics = fut.result()
                        if metrics:
                            seed_metrics_list.append(metrics)
                            print(f"  ✓ Seed {seed} 完成")
                        else:
                            print(f"  ✗ Seed {seed} 无有效指标")
                    except Exception as exc:
                        print(f"  ✗ Seed {seed} 异常: {exc}")

            # 计算该参数值下的平均值
            if seed_metrics_list:
                avg_metrics = {}
                keys_to_avg = ['f1_score', 'recall', 'precision', 'accuracy', 'auroc', 'prauc']
                for key in keys_to_avg:
                    vals = [float(m[key]) for m in seed_metrics_list if key in m]
                    if vals:
                        avg_metrics[key] = f"{sum(vals) / len(vals):.4f}"

                # 保留参数量（各种子应一致）
                if 'model_params_trainable' in seed_metrics_list[0]:
                    avg_metrics['model_params_trainable'] = seed_metrics_list[0]['model_params_trainable']

                # 记录平均结果（加锁写文件）
                with _file_lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        f.write(f"\n>>> AVERAGE RESULTS for {group_name}={val} (over {len(seed_metrics_list)} seeds):\n")
                        for k, v in avg_metrics.items():
                            f.write(f"  {k}: {v}\n")
                        f.write(f"{'='*60}\n")

                group_final_results.append((val, avg_metrics))
            else:
                group_final_results.append((val, None))

        # 打印并存储该组汇总表 (基于平均值)
        print_group_summary(group_name, desc, group_final_results)
        all_group_results[group_name] = group_final_results

    # ── 全部汇总 ──
    print(f"\n{'='*70}")
    print(f"  全部参数敏感性分析完成")
    print(f"  结果已保存至: {output_file}")
    print(f"{'='*70}\n")

    # 将均值汇总表也写入文件
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(f"\n\n{'='*70}\n")
        f.write(f"  FINAL SUMMARY (AVERAGE OVER SEEDS)\n")
        f.write(f"{'='*70}\n\n")
        for group_name, results in all_group_results.items():
            desc = SENSITIVITY_GROUPS[group_name]["desc"]
            f.write(f"--- {desc} ({group_name}) (Average) ---\n")
            f.write(f"{'Value':>8} | {'F1':>8} {'Recall':>8} {'Prec':>8} {'PRAUC':>8} {'Params':>10}\n")
            f.write(f"{'-'*60}\n")
            for val, metrics in results:
                if metrics is None:
                    f.write(f"{str(val):>8} | FAILED\n")
                    continue
                f1 = metrics.get('f1_score', '-')
                rec = metrics.get('recall', '-')
                prec = metrics.get('precision', '-')
                prauc = metrics.get('prauc', '-')
                params = metrics.get('model_params_trainable', '-')
                f.write(f"{str(val):>8} | {f1:>8} {rec:>8} {prec:>8} {prauc:>8} {params:>10}\n")
            f.write(f"\n")


def main():
    parser = argparse.ArgumentParser(description="SABIN 参数敏感性分析")
    parser.add_argument(
        "--groups", nargs="*", default=None,
        help=f"指定要测试的参数组, 默认全部. 可选: {list(SENSITIVITY_GROUPS.keys())}"
    )
    parser.add_argument(
        "--parallel", type=int, default=None,
        help=f"并发种子数, 默认 {CUDA_MAX_PARALLEL}. A100 80GB 推荐 3-5, 40GB 推荐 2-3"
    )
    args = parser.parse_args()

    if args.groups is None:
        groups_to_run = list(SENSITIVITY_GROUPS.keys())
    else:
        for g in args.groups:
            if g not in SENSITIVITY_GROUPS:
                print(f"未知参数组: {g}, 可选: {list(SENSITIVITY_GROUPS.keys())}")
                sys.exit(1)
        groups_to_run = args.groups

    if args.parallel is not None:
        print(f"[并行模式] 并发种子数: {args.parallel}")
    else:
        print(f"[并行模式] 并发种子数: {CUDA_MAX_PARALLEL} (默认, 可用 --parallel N 调整)")

    run_sensitivity(groups_to_run, max_parallel=args.parallel)


if __name__ == "__main__":
    main()
