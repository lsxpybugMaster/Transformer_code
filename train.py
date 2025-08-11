import torch
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader,random_split

# dataset.py | model.py | config.py | validation.py
from dataset import BilingualDataset,causal_mask 
from model import build_transformer
from config import get_config, get_weights_file_path, latest_weights_file_path
from validation import run_validation

# 🤗的模型库
from datasets import load_dataset
# 🤗的分词器库
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

# 进行相对地址绝对地址转换的第三方库
from pathlib import Path
from tqdm import tqdm

# 从opus_books数据集中获取句子 
def get_all_sentences(ds,lang):
    for item in ds:
        yield item['translation'][lang]


def get_or_build_tokenizer(config,ds,lang):
    # 通过对字符串中{}进行format替换来获取分词器的路径
    # 原定义: "tokenizer_folder": "tokenizer";   "tokenizer_file": "tokenizer_{0}.json";
    # tokenizer_path = Path(config['tokenizer_file'].format(lang))
    tokenizer_path = Path(config['tokenizer_folder']) / config['tokenizer_file'].format(lang)

    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(
            special_tokens = ["[UNK]","[PAD]","[SOS]","[EOS]"],
            min_frequency = 2
        )
        tokenizer.train_from_iterator(get_all_sentences(ds,lang),trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


# OPUS数据集
# 可以获取token数据集与分词器
def get_ds(config):
    # 从🤗datasets加载数据集失败
    # 下载数据集至本地
    # [FAILED:] ds_raw = load_dataset(f"{config['datasource']}",f"{config['lang_src']}-{config['lang_tgt']}",split = 'train')
    
    if config['lang_tgt'] == 'it':
        ds_raw = load_dataset("parquet", data_files="data/en-it.parquet")["train"]
    elif config['lang_tgt'] == 'zh':
        # 这个是英译中数据集,仅取30000行
        ds_raw = load_dataset("parquet", data_files="data/en-zh.parquet")["train"].select(range(30000))
    else:
        raise ValueError(f"Unsupported target language: {config['lang_tgt']}")
        
    # 获取分词器
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    # 90%训练集, 10%验证集
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size   
    train_ds_raw, val_ds_raw = random_split(ds_raw, [train_ds_size, val_ds_size])

    # 构建真正数据集
    # dataset.BilingualDataset将text转换为添加了特殊token的序列
    train_ds = BilingualDataset(
        train_ds_raw,
        tokenizer_src,
        tokenizer_tgt,
        config['lang_src'],
        config['lang_tgt'],
        config['seq_len'],
    )
    val_ds = BilingualDataset(
        val_ds_raw,
        tokenizer_src,
        tokenizer_tgt,
        config['lang_src'],
        config['lang_tgt'],
        config['seq_len'],
    )

    # 寻找源语言和目标语言的最长值
    max_len_src = 0
    max_len_tgt = 0

    # 对每一行的源语言和目标语言进行token转换并计算最长的token值
    for item in ds_raw:
        src_ids = tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids = tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src = max(max_len_src, len(src_ids))
        max_len_tgt = max(max_len_tgt, len(tgt_ids))

    print(f'Max length of source sentence: {max_len_src}')
    print(f'Max length of target sentence: {max_len_tgt}')

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'], shuffle=True)
    val_dataloader   = DataLoader(val_ds, 1, shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

def get_model(config,vocab_src_len,vocab_tgt_len):
    model = build_transformer(
        src_vocab_size=vocab_src_len,
        tgt_vocab_size=vocab_tgt_len,
        src_seq_len=config['seq_len'],
        tgt_seq_len=config['seq_len'],
        d_model=config['d_model'],
        # 其余采取默认参数
    )
    return model    

### transformer训练的入口
'''
Teacher Forcing : 训练时无需自回归,并行预测
训练时:
label: [1,2,3,4,5,</s>]
ShiftRight: [<s>,1,2,3,4,5]
注意前序token都为正确答案
位置0预测    [<s>,_,X,X,X,X]  预测 0
位置1预测    [<s>,1,_,X,X,X]  预测 2
位置2预测    [<s>,1,2,_,X,X]  预测 3
位置3预测    [<s>,1,2,3,_,X]  预测 9
位置4预测    [<s>,1,2,3,4,_]  预测 5
一次前向计算同时得到：
pred: [0,2,3,9,5]
label:[1,2,3,4,5]
进行loss计算

而推理时没有正确答案作为前序token
所以需要自回归逐步生成token
'''

def train_model(config):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    device = torch.device(device)

    # 创建存储权重文件的路径
    #  "datasource"    : 'opus_books', 
    #  "model_folder"  : "weights",
    Path(f"{config['datasource']}_{config['model_folder']}").mkdir(parents=True, exist_ok=True)

    # 创建Tokenizer文件存储路径
    Path(config['tokenizer_folder']).mkdir(parents=True, exist_ok=True)

    # 获取数据集
    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(config)

    # 获取模型
    # 注意源语言和目标语言的词汇表大小是由训练完的分词器提供的
    model = get_model(config,tokenizer_src.get_vocab_size(), tokenizer_tgt.get_vocab_size()).to(device)

    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], eps=1e-9)

    
    # 支持导入预训练权重
    initial_epoch = 0
    global_step = 0
    preload = config['preload'] # "preload" : "latest",
   
    # 是否预加载模型
    model_filename = None
    if preload == 'latest':
        model_filename = latest_weights_file_path(config) # 没有返回None
    elif preload: # preload为epoch值
        model_filename = get_weights_file_path(config,preload)
    else:
        model_filename = None

    # 预加载
    if model_filename:
        print(f"Preloading model {model_filename}")
        state = torch.load(model_filename)
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
    else:
        print("No preloaded model found, starting from scratch.")

    # 损失函数
    '''
    例子:
    预测 [SOS] 12 20 23 00 00 00    00
    标签 [SOS] 11 20 23 19 67 [EOS] 00
    '''
    loss_fn = nn.CrossEntropyLoss(
        # 忽略[PAD]的损失计算
        ignore_index=tokenizer_src.token_to_id('[PAD]'),
        label_smoothing=0.1
    ).to(device)

    # 训练管线
    for epoch in range(initial_epoch,config['num_epochs']):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader,desc = f"Processing Epoch {epoch:02d}")
        
        # dataloader建立时便确定了batch的大小
        for batch in batch_iterator:
            # 注意dataset的__getitem__返回的是字典
            encoder_input = batch['encoder_input'].to(device) #(b,seq_len)
            # decoder_input 为 Lable + ShiftRight , 实现TeacherForcing
            decoder_input = batch['decoder_input'].to(device) #(b,seq_len)
            encoder_mask = batch['encoder_mask'].to(device) #(b,1,1,seq_len)
            decoder_mask = batch['decoder_mask'].to(device) #(b,1,seq_len,seq_len)

            # transformer模型的前向传播 
            # 等价 model.forward(encoder_input,decoder_input,encoder_mask,decoder_mask) 
            # (b,seq_len) -> (b,seq_len,d_model)
            encoder_output = model.encode(encoder_input,encoder_mask)
            decoder_output = model.decode(encoder_output,encoder_mask,decoder_input,decoder_mask)
            # (b,seq_len,d_model) -> (b,seq_len,tgt_vocab_size)
            proj_output = model.project(decoder_output) #(b,seq_len,tgt_vocab_size)

            # 获取预测值后获取标签进行loss计算
            #  (b,seq_len,tgt_vocab_size) -> (b * seq_len,tgt_vocab_size)
            pred = proj_output.view(-1,tokenizer_tgt.get_vocab_size()) 
            #  (b,seq_len) -> (b * seq_len)
            label = batch['label'].view(-1).to(device)
            '''
            Pytorch交叉熵函数要求:
            输入的形状为 (N, C) 其中N是批大小,C是类别数
            标签的形状为 (N,)   其中每个值是[0, C-1]之间的整数
            
            例子(设词表=4):
            Pred: [[1.2,  0.5, -0.3, 0.1],
                   [0.8, -0.2,  1.5, 0.4]]
            Label: [2, 
                    0]
            计算交叉熵(仅展示第一行):
            STEP1 : Softmax 
                   [0.49,0.24,0.11,0.16]
            STEP2 : 交叉熵
                   -log(0.11) 标签为2,仅计算位置3 
            STEP3 : 对所有行计算交叉熵,损失求平均
            '''
            # 交叉熵函数计算loss
            loss = loss_fn(pred,label)
            # tqdm的打印函数(print会打乱进度条显示)
            batch_iterator.set_postfix({"loss":f"{loss.item():6.3f}"})

            # 反向传播
            loss.backward()

            # 更新参数
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            # 测试 : 每step结束验证
            run_validation(model,val_dataloader,tokenizer_src,tokenizer_tgt,config['seq_len'],device,
                           lambda msg:batch_iterator.write(msg),global_step)


        # 每epoch结束验证
        run_validation(model,val_dataloader,tokenizer_src,tokenizer_tgt,config['seq_len'],device,
                       lambda msg:batch_iterator.write(msg),global_step)

        # 每个epoch保存一次模型,如果中途训练间断可以使用上一次epoch的权重
        # 拼接获取含当前epoch信息的文件路径字符串
        model_filename = get_weights_file_path(config, f"{epoch:02d}")

        # 保存模型权重
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)

# 进入虚拟环境
# .venv\Scripts\activate
# 退出虚拟环境
# deactivate
if __name__ == "__main__":
    # 在config.py中保存了配置
    config = get_config()
    train_model(config)

