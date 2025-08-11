# Transformer from Scratch
Learn from https://github.com/hkproj/pytorch-transformer
使用Transformer实现翻译任务

## Data
使用🤗HuggingFace `opus_books`数据集
- 已有一个英文翻译意大利文的数据集在`data`文件夹中
- 英译中数据集请下载: https://huggingface.co/datasets/Helsinki-NLP/opus-100/tree/main/en-zh
- 其余数据集: https://huggingface.co/datasets/Helsinki-NLP/opus-100


## Config
在`config.py`中配置信息,自动切换任务
- `lang_tgt` : `it`:意大利文  `zh`:中文

## Use
- `z_train_test.ipynb` 进行训练
- `z_Inference_test.ipynb` 进行推理,测试

## File Structure
一些较大的文件夹被忽略,实际项目的结构为:
```bash
Transformer/
├── data/
│   ├── en-it.parquet
│   └── en-zh.parquet
├── opus_books_weights/
│   ├── tmodel_00.pt
│   └── tmodel_01.pt
├── tokenizer/
│   └── tokenizer_{lang}.json
└── otherfiles
```
  

