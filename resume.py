
from ultralytics import YOLO
from multiprocessing import freeze_support
# import warnings
# warnings.filterwarnings('ignore')

if __name__ == '__main__':
    freeze_support()
    
    # 方式1：自动续训（推荐）
    # 加载模型时直接指定"续训模式"，YOLO会自动找到 runs/train/garbage_scratch_train/ 下的最新检查点
    model = YOLO('runs/train/garbage_scratch_train16/weights/last.pt')
    
    # 执行续训（resume=True 是核心）
    results = model.train(
        resume=True,  # 关键：开启续训，从last.pt的epoch继续
        # # 续训时可以调整部分参数（比如batch、lr0等），未指定的参数沿用之前的配置
        # batch=12,     # 若之前爆显存，可在此调整批次
        # device=0,
        # workers=2,
    )

    # 方式2：指定具体检查点文件（适合多任务/多版本场景）
    # model = YOLO('runs/train/garbage_scratch_train/weights/last.pt')
    # results = model.train(resume='runs/train/garbage_scratch_train/weights/last.pt')