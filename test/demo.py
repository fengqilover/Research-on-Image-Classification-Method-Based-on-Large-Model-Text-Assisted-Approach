# encoding=utf8
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler


# ********* 新增：自动下载数据的辅助函数 *********#
def check_and_download_dataset(file_path):
    """
    检查数据集是否存在，不存在则自动下载并格式化
    """
    if os.path.exists(file_path):
        return

    print(f"Warning: 正在路径 {file_path} 未找到数据集。")
    print(">>> 正在尝试自动下载 Fashion-MNIST 并生成格式...")

    try:
        from tensorflow.keras.datasets import fashion_mnist
    except ImportError:
        raise ImportError("自动下载需要 tensorflow 库。请运行: pip install tensorflow")

    (x_train, y_train), _ = fashion_mnist.load_data()

    # 2. 构建符合题目要求的字典结构: {label: [100张图像列表]}
    dataset_dict = {}
    for i in range(10):
        # 找到属于该类别的所有图像索引
        indices = np.where(y_train == i)[0]
        # 只取前100张（严格遵守题目定义的“每类100张”）
        selected_imgs = [x_train[idx] for idx in indices[:100]]
        dataset_dict[i] = selected_imgs

    # 3. 确保目录存在
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    # 4. 保存为pkl文件
    with open(file_path, 'wb') as f:
        pickle.dump(dataset_dict, f)

    print(f">>> 数据集已生成并保存至: {file_path}")


# ********* 结束新增 *********#

def load_dataset(file_name):
    '''
    从文件读入数据集
    '''
    # --- 修改点：加载前先检查，没有则下载 ---
    check_and_download_dataset(file_name)
    # ------------------------------------

    with open(file_name, 'rb') as f:
        raw_dataset = pickle.load(f)
        example_image = raw_dataset[0][0]
    num_classes = len(raw_dataset)
    dataset = np.empty((0, example_image.size))
    labels = np.empty((0, 1))
    for i_class in range(num_classes):
        num_images = len(raw_dataset[i_class])
        for i_image in range(num_images):
            image = raw_dataset[i_class][i_image]
            features = image.flatten()
            dataset = np.vstack((dataset, features))
            labels = np.vstack((labels, i_class))
    return dataset, labels


class Classifier:
    def __init__(self):
        self.model = None
        # 这里使用了相对路径，如果报错，脚本会自动创建 ./step1 文件夹
        self.train_dataset, self.train_labels = load_dataset('./step1/training_dataset.pkl')

        # 使用RobustScaler替代StandardScaler
        self.scaler = RobustScaler()
        self.train_dataset = self.scaler.fit_transform(self.train_dataset)

        # 数据增强
        self.train_dataset, self.train_labels = self._augment_with_noise(
            self.train_dataset,
            self.train_labels,
            noise_levels=[0.05, 0.1, 0.2, 0.3, 0.5]
        )

    def train(self):
        # 超强随机森林配置
        self.model = RandomForestClassifier(
            n_estimators=400,
            max_depth=30,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',
            bootstrap=True,
            oob_score=True,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            max_samples=0.9
        )
        train_labels = self.train_labels.ravel()
        self.model.fit(self.train_dataset, train_labels)

    def predict(self, test_dataset):
        test_dataset_scaled = self.scaler.transform(test_dataset)
        predicted_labels = self.model.predict(test_dataset_scaled)
        return predicted_labels

    def _augment_with_noise(self, dataset, labels, noise_levels):
        augmented_data = [dataset]
        augmented_labels = [labels]
        for noise_level in noise_levels:
            noise = np.random.normal(0, noise_level, dataset.shape)
            noisy_data = dataset + noise
            augmented_data.append(noisy_data)
            augmented_labels.append(labels)
        return np.vstack(augmented_data), np.vstack(augmented_labels)


# ********* 测试入口 *********#
if __name__ == "__main__":
    print("正在初始化分类器...")
    try:
        clf = Classifier()
        print("正在训练模型...")
        clf.train()

        # 简单自测
        predictions = clf.predict(clf.train_dataset)
        acc = np.mean(predictions == clf.train_labels.ravel())
        print(f"✅ 模型训练完成！训练集自测准确率: {acc * 100:.2f}%")
        print("（注意：这只是训练集的准确率，真实测试集包含噪声，效果会略低但更真实）")

    except Exception as e:
        print(f"\n❌ 发生错误: {e}")