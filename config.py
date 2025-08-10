from pathlib import Path

# 获取全局配置
def get_config():
    return {
        "batch_size" : 8,
        "num_epochs" : 20,
        "lr"         : 1e-4,
        "seq_len"    : 350,
        "d_model"    : 512,
        # 在这里指定数据集名称,通过不同字符串拼接对应的子数据集
        "datasource" : 'opus_books', 
        "lang_src"   : 'en',
        "lang_tgt"   : 'it',
        # 在这里指定模型名称,通过不同字符串拼接对应的模型
        "model_folder"  : "weights",
        "model_basename": "tmodel_",
        "preload"       : "latest",
        "tokenizer_folder": "tokenizer",
        "tokenizer_file": "tokenizer_{0}.json",
        "experiment_name": "runs/tmodel"
    }

# 加载/保存模型权重的辅助函数
def get_weights_file_path(config, epoch: str):
    
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    
    # 获取训练至epoch代时模型权重文件的路径
    model_filename = f"{config['model_basename']}{epoch}.pt"
    
    # 拼接路径
    # ../opus_books_weights/tmodel_<epoch>.pt
    return str(Path('.') / model_folder / model_filename)

# 找最新的epoch对应的路径
def latest_weights_file_path(config):
    model_folder = f"{config['datasource']}_{config['model_folder']}"
    # 按通配符查找所有模型权重文件
    model_filename = f"{config['model_basename']}*"
    weight_files = list(Path(model_folder).glob(model_filename))
    if len(weight_files) == 0:
        return None
    weight_files.sort()
    return str(weight_files[-1])