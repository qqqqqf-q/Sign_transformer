#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境设置模块
解决常见的库冲突和性能问题
必须在导入numpy、pandas等科学计算库之前调用
"""

import os
import warnings


def setup_environment():
    """设置环境变量和警告过滤器"""
    # 解决OpenMP库冲突问题
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    # 设置线程数，避免过度并行化
    if 'OMP_NUM_THREADS' not in os.environ:
        os.environ['OMP_NUM_THREADS'] = '4'

    if 'MKL_NUM_THREADS' not in os.environ:
        os.environ['MKL_NUM_THREADS'] = '4'

    if 'OPENBLAS_NUM_THREADS' not in os.environ:
        os.environ['OPENBLAS_NUM_THREADS'] = '4'

    if 'NUMEXPR_NUM_THREADS' not in os.environ:
        os.environ['NUMEXPR_NUM_THREADS'] = '4'

    # 过滤常见警告
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="pandas")
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")

    # 设置pandas显示选项
    try:
        import pandas as pd
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', 50)
    except ImportError:
        pass

    # 打印环境信息
    # print("环境设置完成:")
    # print(f"   - OpenMP线程数: {os.environ.get('OMP_NUM_THREADS', '未设置')}")
    # print(f"   - MKL线程数: {os.environ.get('MKL_NUM_THREADS', '未设置')}")
    # print("   - OpenMP库冲突: 已解决")
    # print("   - 警告过滤: 已启用")


# 自动设置
if __name__ != "__main__":
    setup_environment()

if __name__ == "__main__":
    setup_environment()
    print("环境设置测试完成")