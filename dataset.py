import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tokenizers import Tokenizer

# 构建双语数据集
class BilingualDataset(Dataset):

    def __init__(self, 
                 ds, # 需要包装的🤗数据集对象
                 tokenizer_src: Tokenizer, 
                 tokenizer_tgt: Tokenizer, 
                 src_lang: str,
                 tgt_lang: str,
                 seq_len: int):
        super().__init__()
        self.ds = ds
        self.tokenizer_src = tokenizer_src
        self.tokenizer_tgt = tokenizer_tgt
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.seq_len = seq_len

        # 注意是转换目标语言的token用于解码器预测
        self.sos_token = torch.tensor([tokenizer_tgt.token_to_id("[SOS]")],dtype=torch.int64)
        self.eos_token = torch.tensor([tokenizer_tgt.token_to_id("[EOS]")],dtype=torch.int64)
        self.pad_token = torch.tensor([tokenizer_tgt.token_to_id("[PAD]")],dtype=torch.int64)


    def __len__(self):
        return len(self.ds)
    
    '''
    OPUS 数据集
    id  |  translation
    0   |  { "de": "Zweites Kapitel", "en": "CHAPTER II" }
    '''
    def __getitem__(self, idx):
        src_target_pair = self.ds[idx]
        src_text = src_target_pair['translation'][self.src_lang]
        tgt_text = src_target_pair['translation'][self.tgt_lang]

        # Text -> tokens
        enc_input_tokens = self.tokenizer_src.encode(src_text).ids
        dec_input_tokens = self.tokenizer_tgt.encode(tgt_text).ids

        # 给token填充[PAD]使所有句子达到seqlen
        # encoder 计算数量时需要减去[SOS][EOS]
        enc_pad_tokens_num = self.seq_len - len(enc_input_tokens) - 2
        # decoder 计算数量时仅需减去[SOS] 即Shift Right
        '''
        input : [SOS]  This  is           transformer  [PAD] [PAD]
        label : This   is    transformer  [EOS]        [PAD] [PAD]
        '''
        dec_pad_tokens_num = self.seq_len - len(dec_input_tokens) - 1

        if enc_pad_tokens_num < 0 or dec_pad_tokens_num < 0:
            raise ValueError(f"句子长度超过设定的最大长度{self.seq_len}")

        # 构造真正Token序列   [SOS] tokens [EOS] [PAD] ... [PAD]
        encoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(enc_input_tokens,dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * enc_pad_tokens_num, dtype=torch.int64),
            ],
            dim = 0,
        )

        # Shift Right        [SOS] tokens [PAD] ... [PAD]
        decoder_input = torch.cat(
            [
                self.sos_token,
                torch.tensor(dec_input_tokens,dtype=torch.int64),
                torch.tensor([self.pad_token] * dec_pad_tokens_num, dtype=torch.int64),
            ],
            dim = 0,     
        )

        # 标签数据            tokens [PAD] ... [PAD] [EOS]
        label = torch.cat(
            [ 
                torch.tensor(dec_input_tokens,dtype=torch.int64),
                self.eos_token,
                torch.tensor([self.pad_token] * dec_pad_tokens_num,dtype=torch.int64),
            ],
            dim = 0,
        )

        # 所需数据是否都填充到了最大长度?
        assert encoder_input.shape[0] == self.seq_len
        assert decoder_input.shape[0] == self.seq_len
        assert label.shape[0] == self.seq_len

        return {
            "encoder_input": encoder_input, # (seq_len)
            "decoder_input": decoder_input, # (seq_len)
            
            
            "encoder_mask" : 
                (encoder_input != self.pad_token).
                unsqueeze(0).unsqueeze(0).int(), # (1, 1, seq_len)
            "decoder_mask" :
                (decoder_input != self.pad_token).unsqueeze(0).int()
                & causal_mask(self.seq_len), 
                # (1, seq_len) & (1, seq_len, seq_len)
    
            "label": label, # (seq_len)
            "src_text": src_text,
            "tgt_text": tgt_text,
        }
    
'''
[[[T, F, F]
  [T, T, F]
  [T, T, T]]] T代表允许进行注意力机制
'''
def causal_mask(size):
    mask = torch.triu(torch.ones((1, size, size)), diagonal=1).type(torch.int)
    return mask == 0

'''
padding掩码问题:
其实padding掩码仅需要确保query不会注意到key中的padding部分即可
'''
# 测试
# def pad_mask(tokens,pad_token: int):
#     return (tokens != pad_token).unsqueeze(0).unsqueeze(0)

# tokens = torch.tensor([1, 2, 3, 0, 0], dtype=torch.int64)
# score  = torch.ones(1,5,5,dtype=torch.int64)
# mask = pad_mask(tokens, 0)
# print(score & mask & mask.transpose(1,2))  

