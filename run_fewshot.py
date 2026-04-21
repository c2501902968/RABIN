"""
Few-Shot 敏感性分析实验 (run_fewshot.py)
==============================================
在不同 shot_size 下比较多个算法的性能。

shot_size:
  0.05 (5%), 0.10 (10%), 0.20 (20%), 0.50 (50%), -1 (100% Full-Shot)

算法:
  Sabin, RevClassify-b (bipartite_gnn), RevClassify (deepsets)

种子固定为 42。

用法:
  python run_fewshot.py                                   # 运行全部算法 & 全部 shot_size
  python run_fewshot.py --algos Sabin                     # 只测 SABIN
  python run_fewshot.py --shots 0.05 0.1                  # 只测 5% 和 10%
  python run_fewshot.py --algos Sabin RevClassify --shots 0.1 -1
"""

import subprocess
import sys
import re
import argparse
import threading
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from collections import OrderedDict


# =====================================================================
#   指标提取 (复用 run_sensitivity.py 的逻辑)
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
#   实验配置
# =====================================================================

ALGORITHMS = OrderedDict({
    "Sabin": "sabin",
    # "RevClassify-BP": "bipartite_gnn",
    # "RevClassify-DS": "deepsets",
})

# shot_size: -1 表示 100% (Full-Shot)
SHOT_SIZES = [0.05, 0.10, 0.20, 0.50]

# 单卡 4090(24GB) 默认并发数: 同时跑多少个 seed 实验 (可通过 --parallel 覆盖)
# 建议 2 起步，若显存余量充足再尝试 3。
CUDA_MAX_PARALLEL = 2

# 每个并发子进程的数据加载线程数。
# 总线程数大约为 parallel * per_process_workers，避免超过机器可承受上限。
PER_PROCESS_DATA_WORKERS = 4
MAX_OOM_RETRIES = 2

# 文件写入锁 —— 保证多线程并发写结果文件时不混乱
_file_lock = threading.Lock()

def shot_label(shot):
    """将 shot_size 转换为可读标签"""
    if shot == -1:
        return "100%"
    return f"{int(shot * 100)}%"


def is_oom_output(output_lines):
    """Heuristically detect CUDA OOM from subprocess output."""
    text = "\n".join(output_lines).lower()
    oom_markers = [
        "out of memory",
        "cuda out of memory",
        "cublas_status_alloc_failed",
        "cuda error: an illegal memory access",
    ]
    return any(marker in text for marker in oom_markers)


# =====================================================================
#   运行与记录
# =====================================================================

def write_metrics_to_file(output_file, algo_name, shot, seed, metrics):
    """Write extracted metrics to file (线程安全)"""
    with _file_lock:  # 并发写入保护
        with open(output_file, 'a', encoding='utf-8') as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Algorithm: {algo_name}, Shot Size: {shot_label(shot)} ({shot}), Seed: {seed}\n")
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


def _run_single(base_cmd, cmd_args, output_file, algo_name, shot, seed):
    """运行单次实验"""
    label = f"{algo_name} shot={shot_label(shot)} seed={seed}"
    print(f"  → Running {label}")

    cmd = base_cmd + cmd_args
    try:
        child_env = os.environ.copy()
        # 限制每个子进程的 OpenMP 线程，降低多进程并发时的 CPU 抢占
        child_env.setdefault("OMP_NUM_THREADS", "4")
        child_env.setdefault("MKL_NUM_THREADS", "4")

        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            bufsize=1,
            universal_newlines=True,
            env=child_env,
        )
        output_lines = []
        for line in process.stdout:
            print(line, end='')
            output_lines.append(line.rstrip('\n\r'))
        
        return_code = process.wait()
        if return_code != 0:
            is_oom = is_oom_output(output_lines)
            raise subprocess.CalledProcessError(return_code, cmd, output="\n".join(output_lines)) from RuntimeError(
                "OOM" if is_oom else "FAILED"
            )
        
        metrics = extract_metrics(output_lines)
        if metrics:
            write_metrics_to_file(output_file, algo_name, shot, seed, metrics)
            print(f"  ✓ Metrics saved to {output_file}")
        
        print(f"  ✓ Finished {label}\n")
        return metrics, False
    except subprocess.CalledProcessError as e:
        output_text = e.output if isinstance(e.output, str) else ""
        oom = "out of memory" in output_text.lower() or "cuda out of memory" in output_text.lower()
        reason = "CUDA OOM" if oom else f"exit={e.returncode}"
        print(f"  ✗ Error: {label}: {reason}\n")
        return None, oom
    except KeyboardInterrupt:
        print("\nInterrupted by user. Exiting...")
        sys.exit(1)


def print_algo_summary(algo_name, results):
    """打印单个算法在不同 shot_size 下的结果汇总表"""
    print(f"\n{'─'*70}")
    print(f"  {algo_name} Few-Shot 敏感性分析结果")
    print(f"{'─'*70}")
    
    header = f"  {'Shot':>8} │ {'F1':>8} {'Recall':>8} {'Prec':>8} {'PRAUC':>8} {'Acc':>8}"
    print(header)
    print(f"  {'─'*8}─┼{'─'*50}")
    
    for shot, metrics in results:
        if metrics is None:
            print(f"  {shot_label(shot):>8} │ {'FAILED':>8}")
            continue
        f1 = metrics.get('f1_score', '-')
        rec = metrics.get('recall', '-')
        prec = metrics.get('precision', '-')
        prauc = metrics.get('prauc', '-')
        acc = metrics.get('accuracy', '-')
        print(f"  {shot_label(shot):>8} │ {f1:>8} {rec:>8} {prec:>8} {prauc:>8} {acc:>8}")
    
    print(f"{'─'*70}\n")


def print_cross_algo_summary(all_results, shot_sizes):
    """打印跨算法对比汇总表 (按 shot_size 分组)"""
    print(f"\n{'━'*80}")
    print(f"  跨算法 Few-Shot 对比汇总 (F1-Score)")
    print(f"{'━'*80}")
    
    # 表头
    algo_names = list(all_results.keys())
    header = f"  {'Shot':>8} │"
    for name in algo_names:
        header += f" {name:>15}"
    print(header)
    print(f"  {'─'*8}─┼{'─'*(16*len(algo_names))}")
    
    for shot in shot_sizes:
        row = f"  {shot_label(shot):>8} │"
        for algo_name in algo_names:
            algo_results = all_results[algo_name]
            # 找到对应 shot 的结果
            metrics = None
            for s, m in algo_results:
                if s == shot:
                    metrics = m
                    break
            if metrics is None:
                row += f" {'FAILED':>15}"
            else:
                f1 = metrics.get('f1_score', '-')
                row += f" {f1:>15}"
        print(row)
    
    print(f"{'━'*80}\n")


# =====================================================================
#   主函数
# =====================================================================

def _run_single_seed(base_cmd, cmd_args, output_file, algo_name, shot, seed):
    """运行单个种子实验的包装函数（供并行调用）"""
    print(f"\n  [Seed {seed}] → {algo_name} shot={shot_label(shot)}")
    metrics, oom = _run_single(base_cmd, cmd_args, output_file, algo_name, shot, seed)
    return seed, metrics, oom


def run_fewshot(algos_to_run, shots_to_run, max_parallel=None):
    seeds = [42, 123, 1024, 2024, 8888]
    base_cmd = [sys.executable, "main.py"]
    output_file = "fewshot_metrics_sabin.txt"
    workers = max_parallel if max_parallel is not None else CUDA_MAX_PARALLEL
    
    # 初始化输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"Few-Shot Sensitivity Analysis (Multi-Seed Parallel)\n")
        f.write(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Algorithms: {list(algos_to_run.keys())}\n")
        f.write(f"Shot Sizes: {[shot_label(s) for s in shots_to_run]}\n")
        f.write(f"Parallel workers: {workers}\n")
        f.write(f"{'='*60}\n\n")

    all_results = OrderedDict()

    for algo_name, algo_config in algos_to_run.items():
        print(f"\n{'='*50}")
        print(f"  算法: {algo_name} (config: {algo_config})")
        print(f"  Shot Sizes: {[shot_label(s) for s in shots_to_run]}")
        print(f"  Seeds: {seeds}  (并行度: {workers})")
        print(f"{'='*50}\n")

        # 写入分组标记
        with _file_lock:
            with open(output_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{'#'*60}\n")
                f.write(f"# Algorithm: {algo_name} ({algo_config})\n")
                f.write(f"{'#'*60}\n")

        algo_final_results = []  # 存储该算法在不同 shot 下的平均结果
        for shot in shots_to_run:
            print(f"\n  --- Shot Size: {shot_label(shot)}  (并行跑 {len(seeds)} 个种子, 最多 {workers} 并发) ---")

            seed_metrics_list = []
            current_workers = workers
            pending_seeds = list(seeds)
            seed_retry_count = {s: 0 for s in seeds}

            while pending_seeds:
                batch = pending_seeds[:current_workers]
                pending_seeds = pending_seeds[current_workers:]
                oom_happened = False
                failed_non_oom = []
                retry_later = []

                if current_workers <= 1:
                    # 串行：避免并发 stdout 导致的解析/汇总不完整问题
                    for seed in batch:
                        cmd_args = [
                            f"+name={algo_name}_shot{shot_label(shot)}_seed{seed}",
                            f"algorithm={algo_config}",
                            f"seed={seed}",
                            f"wandb.mode=offline",
                            f"dataset=elliptic_robust",
                            f"dataset.shot_size={shot}",
                            f"experiment.training.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                            f"experiment.validation.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                            f"experiment.test.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                        ]
                        _, metrics, oom = _run_single_seed(
                            base_cmd, cmd_args, output_file, algo_name, shot, seed
                        )
                        if metrics:
                            seed_metrics_list.append(metrics)
                            print(f"  ✓ Seed {seed} 完成")
                        elif oom:
                            oom_happened = True
                            if seed_retry_count[seed] < MAX_OOM_RETRIES:
                                seed_retry_count[seed] += 1
                                retry_later.append(seed)
                                print(f"  ↺ Seed {seed} OOM, 稍后重试 ({seed_retry_count[seed]}/{MAX_OOM_RETRIES})")
                            else:
                                failed_non_oom.append(seed)
                                print(f"  ✗ Seed {seed} OOM 超过重试次数")
                        else:
                            failed_non_oom.append(seed)
                            print(f"  ✗ Seed {seed} 无有效指标")
                else:
                    with ThreadPoolExecutor(max_workers=current_workers) as executor:
                        future_to_seed = {}
                        for seed in batch:
                            cmd_args = [
                                f"+name={algo_name}_shot{shot_label(shot)}_seed{seed}",
                                f"algorithm={algo_config}",
                                f"seed={seed}",
                                f"wandb.mode=offline",
                                f"dataset=elliptic_robust",
                                f"dataset.shot_size={shot}",
                                f"experiment.training.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                                f"experiment.validation.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                                f"experiment.test.data.num_workers={PER_PROCESS_DATA_WORKERS}",
                            ]
                            fut = executor.submit(
                                _run_single_seed,
                                base_cmd, cmd_args, output_file, algo_name, shot, seed
                            )
                            future_to_seed[fut] = seed

                        for fut in as_completed(future_to_seed):
                            seed = future_to_seed[fut]
                            try:
                                _, metrics, oom = fut.result()
                                if metrics:
                                    seed_metrics_list.append(metrics)
                                    print(f"  ✓ Seed {seed} 完成")
                                elif oom:
                                    oom_happened = True
                                    if seed_retry_count[seed] < MAX_OOM_RETRIES:
                                        seed_retry_count[seed] += 1
                                        retry_later.append(seed)
                                        print(f"  ↺ Seed {seed} OOM, 稍后重试 ({seed_retry_count[seed]}/{MAX_OOM_RETRIES})")
                                    else:
                                        failed_non_oom.append(seed)
                                        print(f"  ✗ Seed {seed} OOM 超过重试次数")
                                else:
                                    failed_non_oom.append(seed)
                                    print(f"  ✗ Seed {seed} 无有效指标")
                            except Exception as exc:
                                failed_non_oom.append(seed)
                                print(f"  ✗ Seed {seed} 异常: {exc}")

                if oom_happened and current_workers > 1:
                    current_workers -= 1
                    print(f"  [AutoTune] 检测到 OOM, 并发降至 {current_workers}")

                # 优先重试 OOM 任务，再继续剩余任务
                pending_seeds = retry_later + pending_seeds
            
            # 计算该 shot 下的平均值
            if seed_metrics_list:
                avg_metrics = {}
                keys_to_avg = ['f1_score', 'recall', 'precision', 'accuracy', 'auroc', 'prauc']
                for key in keys_to_avg:
                    vals = [float(m[key]) for m in seed_metrics_list if key in m]
                    if vals:
                        avg_metrics[key] = f"{sum(vals) / len(vals):.4f}"
                
                # 记录平均结果（加锁写文件）
                with _file_lock:
                    with open(output_file, 'a', encoding='utf-8') as f:
                        f.write(f"\n>>> AVERAGE RESULTS for {algo_name} at {shot_label(shot)} (over {len(seed_metrics_list)} seeds):\n")
                        for k, v in avg_metrics.items():
                            f.write(f"  {k}: {v}\n")
                        f.write(f"{'='*60}\n")
                
                algo_final_results.append((shot, avg_metrics))
            else:
                algo_final_results.append((shot, None))
        
        # 打印并存储该算法的汇总表 (基于平均值)
        print_algo_summary(algo_name, algo_final_results)
        all_results[algo_name] = algo_final_results

    # ── 跨算法对比汇总 ──
    print_cross_algo_summary(all_results, shots_to_run)

    # ── 将均值汇总表写入文件 ──
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(f"\n\n{'='*70}\n")
        f.write(f"  FINAL SUMMARY (AVERAGE OVER SEEDS)\n")
        f.write(f"{'='*70}\n\n")

        for algo_name, results in all_results.items():
            f.write(f"--- {algo_name} (Average) ---\n")
            f.write(f"{'Shot':>8} | {'F1':>8} {'Recall':>8} {'Prec':>8} {'PRAUC':>8} {'Acc':>8}\n")
            f.write(f"{'-'*60}\n")
            for shot, metrics in results:
                if metrics is None:
                    f.write(f"{shot_label(shot):>8} | FAILED\n")
                    continue
                f1 = metrics.get('f1_score', '-')
                rec = metrics.get('recall', '-')
                prec = metrics.get('precision', '-')
                prauc = metrics.get('prauc', '-')
                acc = metrics.get('accuracy', '-')
                f.write(f"{shot_label(shot):>8} | {f1:>8} {rec:>8} {prec:>8} {prauc:>8} {acc:>8}\n")
            f.write(f"\n")

        # 跨算法 F1 (平均值) 对比
        algo_names = list(all_results.keys())
        f.write(f"\n--- Cross-Algorithm Average F1 Comparison ---\n")
        header = f"{'Shot':>8} |"
        for name in algo_names:
            header += f" {name:>15}"
        f.write(header + "\n")
        f.write(f"{'-'*70}\n")
        for shot in shots_to_run:
            row = f"{shot_label(shot):>8} |"
            for algo_name in algo_names:
                metrics = None
                for s, m in all_results[algo_name]:
                    if s == shot:
                        metrics = m
                        break
                if metrics is None:
                    row += f" {'FAILED':>15}"
                else:
                    f1 = metrics.get('f1_score', '-')
                    row += f" {f1:>15}"
            f.write(row + "\n")

    print(f"\n全部实验完成! 结果已保存至: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Few-Shot 敏感性分析实验")
    parser.add_argument(
        "--algos", nargs="*", default=None,
        help=f"指定要测试的算法, 默认全部. 可选: {list(ALGORITHMS.keys())}"
    )
    parser.add_argument(
        "--shots", nargs="*", type=float, default=None,
        help=f"指定要测试的 shot_size, 默认全部. 可选: {SHOT_SIZES}"
    )
    parser.add_argument(
        "--parallel", type=int, default=1,
        help="并发种子数；默认=1表示串行。传入 N>1 才会并行。"
    )
    args = parser.parse_args()

    # 解析算法
    if args.algos is None:
        algos_to_run = ALGORITHMS
    else:
        algos_to_run = OrderedDict()
        for a in args.algos:
            if a not in ALGORITHMS:
                print(f"未知算法: {a}, 可选: {list(ALGORITHMS.keys())}")
                sys.exit(1)
            algos_to_run[a] = ALGORITHMS[a]

    # 解析 shot_size
    if args.shots is None:
        shots_to_run = SHOT_SIZES
    else:
        shots_to_run = []
        for s in args.shots:
            if s == -1 or s == -1.0:
                shots_to_run.append(-1)
            else:
                shots_to_run.append(s)

    print(f"[运行模式] {'串行' if args.parallel <= 1 else f'并行(并发种子数: {args.parallel})'}")

    run_fewshot(algos_to_run, shots_to_run, max_parallel=args.parallel)


if __name__ == "__main__":
    main()
