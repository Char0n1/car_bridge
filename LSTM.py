import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Masking, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
from tensorflow.keras import backend as K
# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# 设置随机种子以确保结果可重现
np.random.seed(42)
tf.random.set_seed(42)

# 参数设置
MAX_TIME_STEPS = 200  # 最大时间步数，根据数据调整
STATIC_FEATURES = 17  # 假设lhs_1000.xlsx中有5个静态特征，根据实际情况调整
N_OUTPUTS = 10  # 输出列数


# 1. 数据加载和预处理函数
def load_and_preprocess_data(sample_range=range(1, 1001)):
    X_time_list = []
    y_list = []
    sequence_lengths = []

    # 加载静态特征
    lhs_df = pd.read_excel("变量抽样值/lhs_1000.xlsx")

    for i in sample_range:
        try:
            # 加载时序特征
            resp_df = pd.read_excel(f"影响线/response_sample_{i}.xlsx", header=None)
            time_series = resp_df.iloc[:, 0].values

            # 加载输出数据
            msz_df = pd.read_csv(f"车桥耦合/MSZ_results_sample{i}.csv", header=None)
            output_data = msz_df.values.T  # 转置为 (10, time_steps)

            # 获取静态特征
            static_features = lhs_df.iloc[i - 1].values

            # 为每个输出列创建一个样本
            for n in range(N_OUTPUTS):
                # 添加列标识作为额外特征
                column_id = np.array([n + 1])

                # 将静态特征和列标识复制到每个时间步
                static_expanded = np.tile(
                    np.concatenate([static_features, column_id]),
                    (len(time_series), 1)
                )

                # 组合时序特征和扩展的静态特征
                combined_features = np.column_stack([time_series, static_expanded])

                X_time_list.append(combined_features)
                y_list.append(output_data[n])
                sequence_lengths.append(len(time_series))

        except FileNotFoundError:
            print(f"文件 {i} 不存在，跳过")
            continue

    return X_time_list, y_list, sequence_lengths


# 2. 加载数据
print("正在加载数据...")
X_time_list, y_list, sequence_lengths = load_and_preprocess_data(range(1, 11))  # 只加载前10个样本以节省时间

print(f"加载了 {len(X_time_list)} 个样本")
print(f"序列长度范围: {min(sequence_lengths)} - {max(sequence_lengths)}")

# 3. 数据填充和标准化
# 填充序列到相同长度
X_padded = pad_sequences(
    X_time_list,
    maxlen=MAX_TIME_STEPS,
    dtype='float32',
    padding='post',
    truncating='post',
    value=0.0
)

y_padded = pad_sequences(
    y_list,
    maxlen=MAX_TIME_STEPS,
    dtype='float32',
    padding='post',
    truncating='post',
    value=0.0
)

# 创建掩码矩阵
mask = np.zeros((len(X_time_list), MAX_TIME_STEPS))
for i, length in enumerate(sequence_lengths):
    mask[i, :length] = 1.0

# 重塑数据以便标准化
X_reshaped = X_padded.reshape(-1, X_padded.shape[2])
y_reshaped = y_padded.reshape(-1, 1)

# 标准化特征
feature_scaler = StandardScaler()
X_scaled = feature_scaler.fit_transform(X_reshaped)
X_scaled = X_scaled.reshape(X_padded.shape)

# 标准化目标
target_scaler = StandardScaler()
y_scaled = target_scaler.fit_transform(y_reshaped)
y_scaled = y_scaled.reshape(y_padded.shape)

# 确保y的形状与模型输出匹配 (添加一个维度)
y_scaled = np.expand_dims(y_scaled, -1)

# 4. 划分训练集和测试集
X_train, X_test, y_train, y_test, mask_train, mask_test = train_test_split(
    X_scaled, y_scaled, mask, test_size=0.2, random_state=42
)

print(f"训练集形状: X_train={X_train.shape}, y_train={y_train.shape}")
print(f"测试集形状: X_test={X_test.shape}, y_test={y_test.shape}")


# 5. 自定义损失函数，考虑序列长度
def masked_mse(y_true, y_pred):
    # 创建掩码
    mask = K.cast(K.not_equal(y_true, 0), K.floatx())

    # 计算均方误差
    squared_error = K.square(y_true - y_pred)

    # 应用掩码
    masked_squared_error = squared_error * mask

    # 计算平均值
    return K.sum(masked_squared_error) / K.maximum(K.sum(mask), 1)


# 6. 构建LSTM模型
def create_lstm_model(input_shape):
    model = Sequential([
        Masking(mask_value=0.0, input_shape=input_shape),
        LSTM(100, activation='relu', return_sequences=True),
        Dropout(0.2),
        LSTM(50, activation='relu', return_sequences=True),
        Dropout(0.2),
        LSTM(25, activation='relu', return_sequences=True),
        Dense(50, activation='relu'),
        Dense(1)  # 输出层，每个时间步预测一个值
    ])

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss=masked_mse,
                  metrics=['mae'])

    return model


# 创建模型
input_shape = (X_train.shape[1], X_train.shape[2])
model = create_lstm_model(input_shape)
model.summary()

# 7. 训练模型 - 使用sample_weight参数传递掩码
print("开始训练模型...")
history = model.fit(
    X_train, y_train,
    sample_weight=mask_train,  # 添加样本权重
    epochs=50,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# 8. 评估模型 - 使用sample_weight参数传递掩码
print("评估模型...")
train_loss, train_mae = model.evaluate(X_train, y_train, sample_weight=mask_train, verbose=0)
test_loss, test_mae = model.evaluate(X_test, y_test, sample_weight=mask_test, verbose=0)

print(f"训练集损失: {train_loss:.4f}, MAE: {train_mae:.4f}")
print(f"测试集损失: {test_loss:.4f}, MAE: {test_mae:.4f}")

# 9. 可视化训练过程
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.title('模型损失')
plt.xlabel('Epoch')
plt.ylabel('损失')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mae'], label='训练MAE')
plt.plot(history.history['val_mae'], label='验证MAE')
plt.title('模型MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.tight_layout()
plt.savefig('training_history.png')
plt.show()


# 10. 进行预测并可视化结果
def inverse_scale_data(scaled_data, scaler, original_shape):
    """将标准化后的数据转换回原始尺度"""
    scaled_reshaped = scaled_data.reshape(-1, 1)
    original = scaler.inverse_transform(scaled_reshaped)
    return original.reshape(original_shape)


# 对测试集进行预测
y_pred_scaled = model.predict(X_test)
y_pred = inverse_scale_data(y_pred_scaled, target_scaler, y_test.shape)
y_test_original = inverse_scale_data(y_test, target_scaler, y_test.shape)

# 可视化几个测试样本的预测结果
n_samples_to_plot = min(3, len(X_test))
plt.figure(figsize=(15, 10))
for i in range(n_samples_to_plot):
    # 获取实际序列长度
    seq_length = np.sum(mask_test[i])

    plt.subplot(n_samples_to_plot, 1, i + 1)
    plt.plot(y_test_original[i, :int(seq_length), 0], label='真实值')
    plt.plot(y_pred[i, :int(seq_length), 0], label='预测值')
    plt.title(f'测试样本 {i + 1} (长度: {int(seq_length)})')
    plt.legend()
plt.tight_layout()
plt.savefig('predictions.png')
plt.show()

# 11. 保存模型
model.save('lstm_time_series_model.h5')
print("模型已保存为 'lstm_time_series_model.h5'")

# 保存标准化器
import joblib

joblib.dump(feature_scaler, 'feature_scaler.pkl')
joblib.dump(target_scaler, 'target_scaler.pkl')
print("标准化器已保存")