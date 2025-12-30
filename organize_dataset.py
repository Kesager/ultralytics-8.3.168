import os
import json
import shutil
from pathlib import Path

# 加载类别映射
with open('datasets/garbage_classify_v2/garbage_classify_rule.json', 'r', encoding='utf-8') as f:
    class_map = json.load(f)

# 数据集路径
data_dir = Path('datasets/garbage_classify_v2')
train_dir = data_dir / 'train_data_v2'
output_train = data_dir / 'train'
output_val = data_dir / 'val'

output_train.mkdir(exist_ok=True)
output_val.mkdir(exist_ok=True)

# 创建类别文件夹
for cls_id, cls_name in class_map.items():
    (output_train / cls_name).mkdir(parents=True, exist_ok=True)
    (output_val / cls_name).mkdir(parents=True, exist_ok=True)

# 读取txt文件，移动图像
txt_files = list(train_dir.glob('*.txt'))
total = len(txt_files)
train_count = int(total * 0.8)

for i, txt_file in enumerate(txt_files):
    with open(txt_file, 'r', encoding='utf-8') as f:
        line = f.read().strip()
        img_name, cls_id = line.split(', ')
        cls_id = int(cls_id)
        cls_name = class_map[str(cls_id)]
    
    img_file = train_dir / img_name
    if img_file.exists():
        if i < train_count:
            shutil.move(str(img_file), str(output_train / cls_name / img_name))
        else:
            shutil.move(str(img_file), str(output_val / cls_name / img_name))

print("数据集组织完成")