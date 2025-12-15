import struct
import numpy as np
from sklearn import svm
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time
import os

def load_binary_data(feat_file, lbl_file, dim=8192):
    print(f"Loading {feat_file}...")
    if not os.path.exists(lbl_file) or not os.path.exists(feat_file):
        print(f"Error: File {feat_file} or {lbl_file} not found.")
        return None, None
        
    # Đọc nhãn
    with open(lbl_file, 'rb') as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    
    # Đọc features
    with open(feat_file, 'rb') as f:
        features = np.frombuffer(f.read(), dtype=np.float32)
    
    # Reshape: [N, dim]
    num_samples = len(labels)
    if len(features) != num_samples * dim:
        print(f"Error: Feature size mismatch. Expected {num_samples*dim}, got {len(features)}")
        return None, None
        
    features = features.reshape(num_samples, dim)
    return features, labels

def main():
    FEATURE_DIM = 8192
    
    # 1. Load Data
    X_train, y_train = load_binary_data("train_features.bin", "train_labels.bin", FEATURE_DIM)
    X_test, y_test = load_binary_data("test_features.bin", "test_labels.bin", FEATURE_DIM)

    if y_test is None or y_train is None:
        return
    if X_train is None or X_test is None or len(X_train) == 0 or len(X_test) == 0:
            print("Error: Empty training or test data.")
            return
    
    print(f"Train shape: {X_train.shape}")
    print(f"Test shape:  {X_test.shape}")

    # 2. Train SVM (RBF Kernel theo yêu cầu đề bài [cite: 157, 158])
    print("\nTraining SVM (Kernel=RBF, C=10, Gamma=auto)...")
    start_time = time.time()
    
    # Cấu hình đúng theo đề bài:
    clf = svm.SVC(kernel='rbf', C=10.0, gamma='scale') # 'scale' tương đương 'auto' hiện đại, hoặc dùng 'auto'
    
    clf.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    print(f"SVM Training Time: {train_time:.2f}s")

    # 3. Evaluate
    print("Evaluating...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n--- SVM Results (Subset) ---")
    print(f"Accuracy: {acc * 100:.2f}% (Target: 60-65%)")
    
    # In thêm Confusion Matrix (đề bài yêu cầu visualization [cite: 520])
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=3)) # type: ignore

if __name__ == "__main__":
    main()