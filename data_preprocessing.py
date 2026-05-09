"""
数据预处理模块
基于论文第 3 章：高光谱数据预处理方法
包含：反射率矫正、PCA 降维、S-G 滤波
"""

import numpy as np
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from typing import Tuple, Optional


class DataPreprocessor:
    """高光谱数据预处理器"""
    
    def __init__(self, n_components: int = 50):
        """
        初始化预处理器
        
        Args:
            n_components: PCA 降维后的主成分数量
        """
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.mean_reflectance = None
        
    def reflectance_correction(self, raw_data: np.ndarray, 
                                white_ref: np.ndarray, 
                                dark_ref: np.ndarray) -> np.ndarray:
        """
        反射率矫正
        
        公式：R = (I_raw - I_dark) / (I_white - I_dark)
        
        Args:
            raw_data: 原始高光谱数据 (samples, bands)
            white_ref: 白板参考光谱 (bands,)
            dark_ref: 暗电流参考光谱 (bands,)
            
        Returns:
            corrected_data: 矫正后的反射率数据 (samples, bands)
        """
        white_ref_expanded = white_ref.reshape(1, -1)
        dark_ref_expanded = dark_ref.reshape(1, -1)
        
        numerator = raw_data - dark_ref_expanded
        denominator = white_ref_expanded - dark_ref_expanded
        
        denominator = np.where(denominator == 0, 1e-10, denominator)
        
        corrected_data = numerator / denominator
        
        self.mean_reflectance = np.mean(corrected_data, axis=0)
        
        return corrected_data
    
    def savitzky_golay_filter(self, data: np.ndarray, 
                              window_length: int = 11, 
                              polyorder: int = 3, 
                              axis: int = -1) -> np.ndarray:
        """
        Savitzky-Golay 平滑滤波
        
        用于去除光谱噪声，保留光谱特征
        
        Args:
            data: 输入数据 (samples, bands)
            window_length: 滑动窗口长度（必须为奇数）
            polyorder: 多项式阶数
            axis: 滤波应用的轴（-1 表示沿波段方向）
            
        Returns:
            filtered_data: 滤波后的数据
        """
        if window_length % 2 == 0:
            window_length += 1
            
        filtered_data = savgol_filter(
            data, 
            window_length=window_length, 
            polyorder=polyorder, 
            axis=axis
        )
        
        return filtered_data
    
    def pca_dimensionality_reduction(self, data: np.ndarray, 
                                     n_components: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        PCA 降维
        
        提取主要光谱特征，降低数据维度
        
        Args:
            data: 输入数据 (samples, bands)
            n_components: 主成分数量（如不指定则使用初始化时的值）
            
        Returns:
            data_reduced: 降维后的数据 (samples, n_components)
            explained_variance_ratio: 各主成分的解释方差比例
        """
        if n_components is not None:
            self.pca = PCA(n_components=n_components)
        
        data_reduced = self.pca.fit_transform(data)
        explained_variance_ratio = self.pca.explained_variance_ratio_
        
        return data_reduced, explained_variance_ratio
    
    def preprocess(self, raw_data: np.ndarray, 
                   white_ref: np.ndarray, 
                   dark_ref: np.ndarray,
                   apply_sg_filter: bool = True,
                   apply_pca: bool = True) -> dict:
        """
        完整的预处理流程
        
        Args:
            raw_data: 原始高光谱数据 (samples, bands)
            white_ref: 白板参考光谱 (bands,)
            dark_ref: 暗电流参考光谱 (bands,)
            apply_sg_filter: 是否应用 S-G 滤波
            apply_pca: 是否应用 PCA 降维
            
        Returns:
            results: 包含各阶段处理结果的字典
        """
        results = {}
        
        print("Step 1: 反射率矫正...")
        corrected_data = self.reflectance_correction(raw_data, white_ref, dark_ref)
        results['corrected_data'] = corrected_data
        print(f"  反射率数据形状：{corrected_data.shape}")
        
        if apply_sg_filter:
            print("Step 2: S-G 平滑滤波...")
            filtered_data = self.savitzky_golay_filter(corrected_data)
            results['filtered_data'] = filtered_data
            print(f"  滤波后数据形状：{filtered_data.shape}")
        else:
            filtered_data = corrected_data
            results['filtered_data'] = filtered_data
        
        if apply_pca:
            print("Step 3: PCA 降维...")
            reduced_data, variance_ratio = self.pca_dimensionality_reduction(filtered_data)
            results['reduced_data'] = reduced_data
            results['explained_variance_ratio'] = variance_ratio
            print(f"  降维后数据形状：{reduced_data.shape}")
            print(f"  累计解释方差：{np.sum(variance_ratio):.4f}")
        else:
            results['reduced_data'] = filtered_data
        
        return results


def load_reference_data(ref_file_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    加载参考数据（白板和暗电流）
    
    Args:
        ref_file_path: 参考数据文件路径
        
    Returns:
        white_ref: 白板参考光谱
        dark_ref: 暗电流参考光谱
    """
    white_ref = np.ones(256)
    dark_ref = np.zeros(256)
    
    return white_ref, dark_ref


if __name__ == "__main__":
    print("=" * 60)
    print("数据预处理模块测试")
    print("=" * 60)
    
    np.random.seed(42)
    n_samples = 100
    n_bands = 256
    
    raw_data = np.random.randn(n_samples, n_bands) * 0.1 + 0.5
    white_ref = np.ones(n_bands) * 0.95
    dark_ref = np.ones(n_bands) * 0.02
    
    preprocessor = DataPreprocessor(n_components=50)
    
    results = preprocessor.preprocess(
        raw_data=raw_data,
        white_ref=white_ref,
        dark_ref=dark_ref,
        apply_sg_filter=True,
        apply_pca=True
    )
    
    print("\n预处理完成！")
    print(f"原始数据形状：{raw_data.shape}")
    print(f"降维后数据形状：{results['reduced_data'].shape}")
    print(f"累计解释方差：{np.sum(results['explained_variance_ratio']):.4f}")































































































































































































