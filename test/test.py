# encoding=utf8
import numpy as np
import pickle

# ********* Begin *********#
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler


# ********* End *********#

def load_dataset(file_name):
    '''
    从文件读入数据集
    被多处调用，请勿删除或改动本函数！！！
    '''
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
        # 加载原始数据
        self.train_dataset, self.train_labels = load_dataset('./step1/training_dataset.pkl')

        # ********* Begin *********#
        # 1. 初始化鲁棒缩放器并拟合训练集
        self.scaler = RobustScaler()
        self.train_dataset = self.scaler.fit_transform(self.train_dataset)

        # 2. 调用数据增强函数，模拟各种噪声环境
        self.train_dataset, self.train_labels = self._augment_with_noise(
            self.train_dataset,
            self.train_labels,
            noise_levels=[0.05, 0.1, 0.2, 0.3, 0.5]
        )
        # ********* End *********#

    def train(self):
        # ********* BEGIN *********#
        # 3. 配置随机森林，针对噪声数据开启平衡权重和自助采样优化
        self.model = RandomForestClassifier(
            n_estimators=400,  # 树的数量
            max_depth=30,  # 控制深度防止过拟合
            min_samples_split=3,
            max_features='sqrt',  # 随机选择特征
            bootstrap=True,
            random_state=42,
            n_jobs=-1,  # 开启全核心加速
            class_weight='balanced'  # 类别权重均衡
        )
        # 展平标签并训练
        train_labels = self.train_labels.ravel()
        self.model.fit(self.train_dataset, train_labels)
        # ********* END *********#

    def predict(self, test_dataset):
        '''
        输入：测试数据 test_dataset: 形状为(1000, 784)的ndarray
        输出：预测结果 predicted_labels: 形状为(1000, )的ndarray
        '''
        # ********* BEGIN *********#
        # 4. 测试数据必须经过相同的 Scaler 转换
        test_dataset_scaled = self.scaler.transform(test_dataset)
        predicted_labels = self.model.predict(test_dataset_scaled)
        # ********* END *********#
        return predicted_labels

    # ********* Begin *********#
    def _augment_with_noise(self, dataset, labels, noise_levels=[0.1, 0.3]):
        '''
        数据增强：通过添加高斯噪声提升模型的稳健性
        '''
        augmented_data = [dataset]
        augmented_labels = [labels]

        for noise_level in noise_levels:
            # 生成与原数据形状一致的噪声
            noise = np.random.normal(0, noise_level, dataset.shape)
            noisy_data = dataset + noise
            augmented_data.append(noisy_data)
            augmented_labels.append(labels)

        # 垂直堆叠所有增强后的数据
        final_dataset = np.vstack(augmented_data)
        final_labels = np.vstack(augmented_labels)

        return final_dataset, final_labels
    # ********* End *********#


# ********* Begin *********#
if __name__ == "__main__":
    # 1. 实例化类
    clf = Classifier()

    # 2. 训练模型
    print("正在训练模型，请稍候...")
    clf.train()

    # 3. 在训练集上进行自我测试（查看拟合情况）
    # 注意：实际比赛或作业中，这里应该传入独立的 test_dataset
    predictions = clf.predict(clf.train_dataset)

    # 4. 计算准确率
    correct = np.sum(predictions == clf.train_labels.ravel())
    total = len(clf.train_labels)
    accuracy = correct / total

    print(f"训练集规模: {total}")
    print(f"训练集上的准确率: {accuracy * 100:.2f}%")
# ********* End *********#