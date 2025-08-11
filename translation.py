# 用于测试模型对非数据集的外部输入语言的翻译结果

import torch
from pathlib import Path

from config import get_config, latest_weights_file_path
from model import build_transformer

# 🤗🤗
from tokenizers import Tokenizer


# 全流程推理管线
def translate(sentence: str):
    
    seq_len = config['seq_len']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    config = get_config()

    # 读取分词器信息构建编码器
    tokenizer_src = Tokenizer.from_file(str(Path(config['tokenizer_folder'] / config['tokenizer_file'].format(config['lang_src']))))
    tokenizer_tgt = Tokenizer.from_file(str(Path(config['tokenizer_folder'] / config['tokenizer_file'].format(config['lang_tgt']))))
    model = build_transformer(tokenizer_src.get_vocab_size(), 
                              tokenizer_tgt.get_vocab_size(), 
                              seq_len, 
                              seq_len, 
                              d_model=config['d_model']).to(device)
    
    # 加载预训练权重
    model_filename = latest_weights_file_path(config)
    state = torch.load(model_filename)
    model.load_state_dict(state['model_state_dict'])

    # 翻译句子 : 自回归模式
    model.eval()
    with torch.no_grad():
        
        # text -> tokens 
        source = tokenizer_src.encode(sentence)
        
        # 为tokens增加特殊标记
        source = torch.cat([
            torch.tensor([tokenizer_src.token_to_id('[SOS]')], dtype=torch.int64), 
            torch.tensor(source.ids, dtype=torch.int64),
            torch.tensor([tokenizer_src.token_to_id('[EOS]')], dtype=torch.int64),
            torch.tensor([tokenizer_src.token_to_id('[PAD]')] * (seq_len - len(source.ids) - 2), dtype=torch.int64)
        ], dim=0).to(device)

        source_mask = (source != tokenizer_src.token_to_id('[PAD]')).unsqueeze(0).unsqueeze(0).int().to(device)
        encoder_output = model.encode(source,source_mask)

        # 自回归模式
        # 初始decoder_input: <s>
        decoder_input = torch.empty(1, 1).fill_(tokenizer_tgt.token_to_id('[SOS]')).type_as(source).to(device)

        while decoder_input.shape[1] < seq_len:
            decoder_mask = torch.triu(torch.ones((1, decoder_input.shape[1], decoder_input.shape[1])), diagonal=1).type(torch.int).type_as(source_mask).to(device)
            out = model.decode(encoder_output,source_mask,decoder_input,decoder_mask)

            prob = model.project(out[:, -1])
            _, next_word = torch.max(prob, dim=1)
            decoder_input = torch.cat([decoder_input, torch.empty(1, 1).type_as(source).fill_(next_word.item()).to(device)], dim=1)

            if next_word == tokenizer_tgt.token_to_id('[EOS]'):
                break

    return tokenizer_tgt.decode(decoder_input[0].tolist())