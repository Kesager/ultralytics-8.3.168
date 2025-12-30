# 从ultralytics库中导入YOLO核心类
from ultralytics import YOLO
import warnings
# 忽略无关警告，让训练日志更清晰
warnings.filterwarnings('ignore')

def train_garbage_model():
    """
    垃圾分类模型训练函数（修复Windows多进程问题）
    """
    # ---------------------- 模式1：纯从头训练（无预训练权重）----------------------
    # 1. 加载"空模型"（通过指定模型配置文件，不加载预训练权重，即从头训练）
    # 可选模型配置文件：yolov8n.yaml/yolov8s.yaml/yolov8m.yaml（垃圾识别推荐s/m，平衡精度与速度）
    model_scratch = YOLO('yolov8s.yaml')  # 仅加载模型结构，无预训练权重

    # 2. 执行纯从头训练（参数与YOLOv5兼容，针对性优化垃圾识别任务）
    results_scratch = model_scratch.train(
        data='datasets/garbage_classify_v2/garbage_classify.yaml',  # 你的垃圾数据集yaml配置文件路径
        epochs=300,  # 从头训练需增加轮数（比迁移学习多2-3倍）
        batch=16,  # 根据GPU显存调整（显存不足改为8/4）
        imgsz=640,  # 输入图片尺寸，垃圾识别推荐640（覆盖小型垃圾目标）
        device=0,  # 训练设备（0=GPU，cpu=CPU，多GPU写0,1），建议显式指定避免自动选择出错
        patience=60,  # 早停耐心值（避免模型未收敛就停止，比默认高）
        project='runs/train',  # 训练结果保存根目录
        name='garbage_scratch_train',  # 本次训练实验名称
        pretrained=False,  # 明确指定不使用预训练权重（从头训练核心参数）
        lr0=0.005,  # 降低初始学习率（避免从头训练初期震荡过大）
        warmup_epochs=10,  # 延长学习率热身轮数（帮助模型平稳进入训练状态）
        mosaic=0.8,  # 开启mosaic扩增（降低概率，避免垃圾目标过度拼接变形）
        workers=4,  # 关键：Windows下关闭多进程数据加载，避免训练报错
        multi_scale=True,    # 多尺度训练（640±50，提升泛化性，显存占用+10%）
        cos_lr=True,         # 余弦学习率衰减（比默认线性更稳定）
        verbose=True,  # 显示详细训练日志，方便排查问题
        save=True,  # 保存训练结果和模型
        val=True,  # 训练过程中验证模型效果
    )
    return results_scratch

# # ---------------------- 模式2：迁移学习（推荐，垃圾识别效率更高）----------------------
# def train_garbage_transfer_model():
#     """
#     垃圾分类模型迁移学习函数
#     """
#     # 1. 加载YOLO通用预训练权重（无需垃圾专用权重，基于COCO通用特征微调）
#     model_transfer = YOLO('yolov8s.pt')  # 加载官方通用预训练权重（n/s/m/l/x可选）

#     # 2. 执行迁移学习微调（轮数更少，精度更高，不易过拟合）
#     results_transfer = model_transfer.train(
#         data='datasets/garbage_classify_v2/garbage_classify.yaml',  # 你的垃圾数据集yaml配置文件路径
#         epochs=100,  # 迁移学习轮数仅需从头训练的1/3
#         batch=16,  # 根据GPU显存调整
#         imgsz=640,  # 输入图片尺寸
#         device=0,  # 训练设备
#         patience=30,  # 常规早停耐心值
#         project='runs/train',  # 训练结果保存根目录
#         name='garbage_transfer_train',  # 本次训练实验名称
#         freeze=10,  # 可选：冻结骨干网络前10层，加快收敛，避免过拟合
#         workers=0,  # Windows下关闭多进程数据加载
#         verbose=True,
#         save=True,
#         val=True,
#     )
#     return results_transfer

# 关键：Windows系统下多进程训练的核心修复
if __name__ == '__main__':
    # 导入多进程支持模块（Windows必需）
    from multiprocessing import freeze_support
    # 启用Windows多进程支持
    freeze_support()
    
    # 启动从头训练（如果要切换迁移学习，注释下面这行，取消注释train_garbage_transfer_model()）
    train_garbage_model()
    # train_garbage_transfer_model()  # 迁移学习（推荐优先使用）