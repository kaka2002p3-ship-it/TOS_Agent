"""
Externalized Cross-Lingual VI <-> EN Technical Glossary loader with mtime cache.
Checks active `TOS_DATA_DIR/glossary_vi_en.json` first, then `data/glossary_vi_en.json`,
merging custom pairs with `DEFAULT_VI_EN_GLOSSARY`.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.logging_utils import get_logger, log_event

BASE_DIR = Path(__file__).resolve().parent.parent.parent
_LOGGER = get_logger("rag.glossary")

DEFAULT_VI_EN_GLOSSARY: List[Tuple[str, str]] = [
    ("lan truyền ngược", "Backpropagation"),
    ("hạ gradient", "Gradient Descent"),
    ("giảm độ dốc", "Gradient Descent"),
    ("tốc độ học", "Learning Rate"),
    ("quá khớp", "Overfitting"),
    ("chưa khớp", "Underfitting"),
    ("điều chuẩn", "Regularization"),
    ("mạng nơ-ron", "Neural Network"),
    ("mạng nơ ron", "Neural Network"),
    ("học máy", "Machine Learning"),
    ("học sâu", "Deep Learning"),
    ("học có giám sát", "Supervised Learning"),
    ("học không giám sát", "Unsupervised Learning"),
    ("học tăng cường", "Reinforcement Learning"),
    ("cây quyết định", "Decision Tree"),
    ("chỉ số gini", "Gini Index"),
    ("độ vẩn đục", "Impurity"),
    ("lợi ích thông tin", "Information Gain"),
    ("cắt tỉa", "Pruning"),
    ("rừng ngẫu nhiên", "Random Forest"),
    ("máy vector hỗ trợ", "Support Vector Machine"),
    ("hồi quy tuyến tính", "Linear Regression"),
    ("hồi quy logistic", "Logistic Regression"),
    ("hồi quy", "Regression"),
    ("phân cụm", "Clustering"),
    ("phân loại", "Classification"),
    ("hàm mất mát", "Loss Function"),
    ("hàm kích hoạt", "Activation Function"),
    ("quy tắc dây chuyền", "Chain Rule"),
    ("đạo hàm riêng", "Partial Derivative"),
    ("cơ chế chú ý", "Attention Mechanism"),
    ("tự chú ý", "Self-Attention"),
    ("nhúng từ", "Word Embedding"),
    ("mô hình ngôn ngữ lớn", "Large Language Model"),
    ("tinh chỉnh", "Fine-tuning"),
    ("truy xuất tăng cường tạo sinh", "Retrieval Augmented Generation"),
    ("tiền xử lý dữ liệu", "Data Preprocessing"),
    ("làm sạch dữ liệu", "Data Cleaning"),
    ("chuẩn hóa dữ liệu", "Data Normalization"),
    ("chuẩn hóa", "Normalization"),
    ("mặt nạ boolean", "Boolean Masking"),
    ("lọc dữ liệu", "Data Filtering"),
    ("giá trị ngoại lai", "Outlier"),
    ("dữ liệu khuyết thiếu", "Missing Data"),
    ("khuyết thiếu", "Missing Values"),
    ("dữ liệu thiếu", "Handling Missing Values"),
    ("giá trị thiếu", "Missing Values"),
    ("giá trị thiếu", "Missing Value"),
    ("làm tan bảng", "melt"),
    ("xoay bảng", "pivot"),
    ("dữ liệu dài", "long format"),
    ("dữ liệu rộng", "wide format"),
    ("xác thực chéo", "Cross Validation"),
    ("ma trận nhầm lẫn", "Confusion Matrix"),
    ("độ chính xác", "Accuracy"),
    ("tầng ẩn", "Hidden Layer"),
    ("trọng số", "Weights"),
    ("độ lệch", "Bias"),
    ("trí tuệ nhân tạo", "Artificial Intelligence"),
    ("xử lý ngôn ngữ tự nhiên", "Natural Language Processing"),
    ("thị giác máy tính", "Computer Vision"),
    ("tìm kiếm theo chiều rộng", "Breadth First Search"),
    ("tìm kiếm theo chiều sâu", "Depth First Search"),
    ("cấu trúc dữ liệu", "Data Structures"),
    ("giải thuật", "Algorithm"),
    ("thuật toán", "Algorithm"),
    ("cơ sở dữ liệu", "Database"),
    ("kiến trúc hệ thống", "System Architecture"),
    ("triển khai", "Deployment"),
    ("bảo mật thông tin", "Information Security"),
    ("mã hóa", "Encryption"),
    ("k láng giềng gần nhất", "K-Nearest Neighbors"),
    ("láng giềng gần nhất", "KNN"),
    ("phân cụm k-means", "K-Means"),
    ("k-means", "K-Means"),
    ("phân cụm phân cấp", "Hierarchical Clustering"),
    ("naive bayes", "Naive Bayes"),
    ("ngây thơ bayes", "Naive Bayes"),
    ("hồi quy ridge", "Ridge Regression"),
    ("hồi quy lasso", "Lasso Regression"),
    ("perceptron", "Perceptron"),
    ("phương pháp khuỷu tay", "Elbow Method"),
    ("chỉ số silhouette", "Silhouette"),
    ("biến mất đạo hàm", "Vanishing Gradient"),
    ("bùng nổ đạo hàm", "Exploding Gradient"),
    ("trích chọn đặc trưng", "Feature Extraction"),
    ("xây dựng đặc trưng", "Feature Engineering"),
    ("khoảng tứ phân vị", "IQR"),
    ("dữ liệu ngoại lai", "Outliers"),
    ("ngoại lai", "Outliers"),
    ("phát hiện ngoại lai", "Outlier Detection"),
    ("biểu đồ hộp", "Boxplot"),
    ("chuẩn hóa z-score", "Standardization"),
    ("z-score", "standardization"),
    ("chuẩn hóa min-max", "Normalization"),
    ("giảm chiều dữ liệu", "Data Reduction"),
    ("phân tích thành phần chính", "PCA"),
    ("hợp nhất dữ liệu", "Data Fusion"),
    ("tích hợp dữ liệu", "Data Integration"),
]

# Backward-compatible constant alias
VI_EN_GLOSSARY: List[Tuple[str, str]] = list(DEFAULT_VI_EN_GLOSSARY)

_GLOSSARY_CACHE: Dict[str, Any] = {"key": None, "pairs": list(DEFAULT_VI_EN_GLOSSARY)}


def invalidate_glossary_cache() -> None:
    """Force reload of glossary JSON on next query."""
    _GLOSSARY_CACHE["key"] = None


def load_vi_en_glossary() -> List[Tuple[str, str]]:
    """
    Load VI <-> EN glossary pairs dynamically from `glossary_vi_en.json`
    (checking TOS_DATA_DIR first, then BASE_DIR/data), merged with defaults.
    """
    active_dir = Path(os.getenv("TOS_DATA_DIR", str(BASE_DIR / "data")))
    candidates = [active_dir / "glossary_vi_en.json", BASE_DIR / "data" / "glossary_vi_en.json"]

    sig_parts = []
    for p in candidates:
        if p.exists():
            st = p.stat()
            sig_parts.append((str(p.resolve()), st.st_mtime_ns, st.st_size))
    cache_key = tuple(sig_parts)

    if cache_key and _GLOSSARY_CACHE.get("key") == cache_key:
        return list(_GLOSSARY_CACHE["pairs"])

    merged: List[Tuple[str, str]] = []
    seen = set()

    for p in candidates:
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        vi_s, en_s = str(item[0]).strip(), str(item[1]).strip()
                        if vi_s and en_s and (vi_s, en_s) not in seen:
                            seen.add((vi_s, en_s))
                            merged.append((vi_s, en_s))
        except Exception as exc:
            log_event(_LOGGER, logging.WARNING, "glossary_load_skipped", file=p.name, error=exc)
            continue

    for vi_s, en_s in DEFAULT_VI_EN_GLOSSARY:
        if (vi_s, en_s) not in seen:
            seen.add((vi_s, en_s))
            merged.append((vi_s, en_s))

    _GLOSSARY_CACHE["key"] = cache_key
    _GLOSSARY_CACHE["pairs"] = merged
    return list(merged)
