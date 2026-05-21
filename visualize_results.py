"""
结果可视化 - 基于已训练模型生成对比图表
直接加载训练好的模型权重和结果，不重新训练
"""
import json
import matplotlib.pyplot as plt
import numpy as np
import os
import torch
import torch.nn as nn
import csv

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

RESULTS_DIR = 'results'
FIGURES_DIR = 'results/figures'
DATA_DIR = 'data'

os.makedirs(FIGURES_DIR, exist_ok=True)


def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)


def load_csv(filepath):
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        return np.array(list(reader), dtype=np.float32)


def get_cnn_results():
    """加载CNN所有PCA配置的结果"""
    results = {}
    for pca in ['PCA_13', 'PCA_46', 'PCA_full']:
        try:
            path = f'{RESULTS_DIR}/cnn_{pca}_results.json'
            data = load_json(path)
            results[pca] = {
                'best_epoch': data['best_epoch'],
                'best_valid_acc': data['best_valid_acc'],
                'final_test_acc': data['final_test_acc'],
                'final_test_f1': data['final_test_f1'],
                'history': data['history']
            }
        except FileNotFoundError:
            print(f'  警告: {path} 未找到')
    return results


def get_transformer_results():
    """加载Transformer结果"""
    try:
        path = f'{RESULTS_DIR}/transformer_training_results.json'
        data = load_json(path)
        return {
            'valid_acc': data.get('valid_accuracy', 0),
            'test_acc': data.get('test_accuracy', 0),
            'test_f1': data.get('test_f1', 0),
            'best_epoch': data.get('best_epoch', 0)
        }
    except FileNotFoundError:
        print(f'  警告: transformer结果文件未找到')
        return None


def plot_pca_comparison(cnn_results, save_dir=FIGURES_DIR):
    """PCA配置对比 - CNN不同PCA维度的准确率柱状图"""
    pcas = []
    valid_accs = []
    test_accs = []

    for pca in ['PCA_13', 'PCA_46', 'PCA_full']:
        if pca in cnn_results:
            pcas.append(pca.replace('PCA_', 'PCA\n'))
            valid_accs.append(cnn_results[pca]['best_valid_acc'])
            test_accs.append(cnn_results[pca]['final_test_acc'])

    if not pcas:
        print('  警告: 没有CNN结果可绘制')
        return

    x = np.arange(len(pcas))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, valid_accs, width, label='Validation Acc', color='steelblue')
    bars2 = ax.bar(x + width/2, test_accs, width, label='Test Acc', color='darkorange')

    ax.set_xlabel('PCA Configuration')
    ax.set_ylabel('Accuracy')
    ax.set_title('CNN Performance with Different PCA Configurations')
    ax.set_xticks(x)
    ax.set_xticklabels(pcas)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2%}',
               ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2%}',
               ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/pca_comparison.png', dpi=150, bbox_inches='tight')
    print(f'  图表已保存: {save_dir}/pca_comparison.png')
    plt.close()


def plot_model_comparison(cnn_results, transformer_result, save_dir=FIGURES_DIR):
    """模型对比 - CNN vs Transformer (使用PCA_46)"""
    if 'PCA_46' not in cnn_results:
        print('  警告: 没有PCA_46结果可对比')
        return

    models = ['CNN\n(PCA_46)', 'Transformer\n(PCA_46)']
    valid_accs = [cnn_results['PCA_46']['best_valid_acc']]
    test_accs = [cnn_results['PCA_46']['final_test_acc']]

    if transformer_result:
        valid_accs.append(transformer_result['valid_acc'])
        test_accs.append(transformer_result['test_acc'])
    else:
        models = models[:1]
        valid_accs = valid_accs[:1]
        test_accs = test_accs[:1]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 6))
    bars1 = ax.bar(x - width/2, valid_accs, width, label='Validation Acc', color='steelblue')
    bars2 = ax.bar(x + width/2, test_accs, width, label='Test Acc', color='darkorange')

    ax.set_xlabel('Model')
    ax.set_ylabel('Accuracy')
    ax.set_title('Model Comparison (PCA_46)')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2%}',
               ha='center', va='bottom', fontsize=10)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{height:.2%}',
               ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_comparison.png', dpi=150, bbox_inches='tight')
    print(f'  图表已保存: {save_dir}/model_comparison.png')
    plt.close()


def plot_training_curves(cnn_results, save_dir=FIGURES_DIR):
    """绘制训练曲线"""
    for pca, data in cnn_results.items():
        history = data['history']
        epochs = history['epoch']
        train_loss = history['train_loss']
        valid_acc = history['valid_acc']
        test_acc = history['test_acc']
        valid_f1 = history['valid_f1']
        test_f1 = history['test_f1']

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        axes[0, 0].plot(epochs, train_loss, 'b-o', linewidth=2, markersize=3)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Training Loss')
        axes[0, 0].set_title(f'Training Loss ({pca})')
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(epochs, valid_acc, 'r-s', label='Valid Acc', linewidth=2, markersize=3)
        axes[0, 1].plot(epochs, test_acc, 'g-^', label='Test Acc', linewidth=2, markersize=3)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Over Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(epochs, valid_f1, 'r-s', label='Valid F1', linewidth=2, markersize=3)
        axes[1, 0].plot(epochs, test_f1, 'g-^', label='Test F1', linewidth=2, markersize=3)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('F1 Score Over Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        current_lr = history['current_lr']
        axes[1, 1].plot(epochs, current_lr, 'm-o', linewidth=2, markersize=3)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle(f'CNN Training with {pca}', fontsize=14, y=1.02)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/cnn_{pca.lower()}_curves.png', dpi=150, bbox_inches='tight')
        print(f'  曲线已保存: {save_dir}/cnn_{pca.lower()}_curves.png')
        plt.close()


def plot_comprehensive_comparison(cnn_results, transformer_result, save_dir=FIGURES_DIR):
    """综合对比图 - 包含所有可用结果"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    configs = []
    valid_accs = []
    test_accs = []

    for pca in ['PCA_13', 'PCA_46', 'PCA_full']:
        if pca in cnn_results:
            configs.append(f'CNN\n{pca}')
            valid_accs.append(cnn_results[pca]['best_valid_acc'])
            test_accs.append(cnn_results[pca]['final_test_acc'])

    if transformer_result:
        configs.append('Transformer\n(PCA_46)')
        valid_accs.append(transformer_result['valid_acc'])
        test_accs.append(transformer_result['test_acc'])

    x = np.arange(len(configs))
    width = 0.35

    axes[0].bar(x - width/2, valid_accs, width, label='Validation Acc', color='steelblue')
    axes[0].bar(x + width/2, test_accs, width, label='Test Acc', color='darkorange')
    axes[0].set_xlabel('Configuration')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('All Experiments Comparison')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(configs, fontsize=9)
    axes[0].legend()
    axes[0].set_ylim(0, 1.1)
    axes[0].grid(axis='y', alpha=0.3)

    for i, (v, t) in enumerate(zip(valid_accs, test_accs)):
        axes[0].text(i - width/2, v, f'{v:.2%}', ha='center', va='bottom', fontsize=8)
        axes[0].text(i + width/2, t, f'{t:.2%}', ha='center', va='bottom', fontsize=8)

    summary_text = 'Results Summary\n' + '='*30 + '\n\n'
    summary_text += 'CNN + PCA_13: {:.2%} (test)\n'.format(cnn_results.get('PCA_13', {}).get('final_test_acc', 0))
    summary_text += 'CNN + PCA_46: {:.2%} (test)\n'.format(cnn_results.get('PCA_46', {}).get('final_test_acc', 0))
    summary_text += 'CNN + PCA_full: {:.2%} (test)\n'.format(cnn_results.get('PCA_full', {}).get('final_test_acc', 0))
    if transformer_result:
        summary_text += 'Transformer: {:.2%} (test)\n'.format(transformer_result['test_acc'])

    best_pca = max(['PCA_13', 'PCA_46', 'PCA_full'],
                   key=lambda p: cnn_results.get(p, {}).get('final_test_acc', 0))
    best_acc = cnn_results[best_pca]['final_test_acc']
    summary_text += f'\nBest: CNN + {best_pca} = {best_acc:.2%}'

    axes[1].text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
                 fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1].axis('off')
    axes[1].set_title('Summary')

    plt.tight_layout()
    plt.savefig(f'{save_dir}/comprehensive_comparison.png', dpi=150, bbox_inches='tight')
    print(f'  综合对比图已保存: {save_dir}/comprehensive_comparison.png')
    plt.close()


def generate_summary_json(cnn_results, transformer_result, save_dir=RESULTS_DIR):
    """生成汇总JSON"""
    summary = {
        'experiments': [],
        'best_result': None
    }

    for pca in ['PCA_13', 'PCA_46', 'PCA_full']:
        if pca in cnn_results:
            summary['experiments'].append({
                'model': 'CNN',
                'feature_method': pca,
                'best_epoch': cnn_results[pca]['best_epoch'],
                'valid_acc': cnn_results[pca]['best_valid_acc'],
                'test_acc': cnn_results[pca]['final_test_acc'],
                'test_f1': cnn_results[pca]['final_test_f1']
            })

    if transformer_result:
        summary['experiments'].append({
            'model': 'Transformer',
            'feature_method': 'PCA_46',
            'best_epoch': transformer_result['best_epoch'],
            'valid_acc': transformer_result['valid_acc'],
            'test_acc': transformer_result['test_acc'],
            'test_f1': transformer_result['test_f1']
        })

    if summary['experiments']:
        summary['best_result'] = max(summary['experiments'], key=lambda x: x['test_acc'])

    path = f'{save_dir}/experiment_results.json'
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'  汇总已保存: {path}')


def main():
    print('='*60)
    print('结果可视化 - 加载已训练模型')
    print('='*60)

    print('\n加载CNN结果...')
    cnn_results = get_cnn_results()
    print(f'  找到 {len(cnn_results)} 个CNN配置结果')

    print('\n加载Transformer结果...')
    transformer_result = get_transformer_results()
    if transformer_result:
        print(f'  Transformer: {transformer_result["test_acc"]:.2%} (test acc)')

    if not cnn_results:
        print('\n错误: 没有找到任何训练结果！')
        print('请先运行训练脚本: tune_cnn.py')
        return

    print('\n生成可视化图表...')

    print('  1. PCA配置对比图')
    plot_pca_comparison(cnn_results)

    print('  2. 模型对比图')
    plot_model_comparison(cnn_results, transformer_result)

    print('  3. 训练曲线图')
    plot_training_curves(cnn_results)

    print('  4. 综合对比图')
    plot_comprehensive_comparison(cnn_results, transformer_result)

    print('\n生成汇总文件...')
    generate_summary_json(cnn_results, transformer_result)

    print('\n' + '='*60)
    print('可视化完成！')
    print(f'图表保存在: {FIGURES_DIR}/')
    print('='*60)


if __name__ == '__main__':
    main()