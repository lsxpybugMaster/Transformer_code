import os
import torch
#🤗
from tokenizers import Tokenizer
from dataset import causal_mask

'''
验证与训练时相同:采用自回归策略
不再有teacherForcing的并行算法了
因为看不到标准答案
'''
def greedy_decode(model,
                  source,
                  source_mask,
                  tokenizer_src: Tokenizer,
                  tokenizer_tgt: Tokenizer,
                  max_len,
                  device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

    encoder_output = model.encode(source,source_mask)

    # 与训练做区分,编码器输出不再是label右移了!
    # input : <s>
    decoder_input = torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)
    
    ## 自回归过程
    while True:
        if decoder_input.size(1) == max_len:
            break

        decoder_mask = causal_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        # 注意力机制不在乎seq_len!
        
        # 输出: (1,cur_len,d_model) 因为decoder_input长度不定
        out = model.decode(encoder_output,source_mask,decoder_input,decoder_mask)
        # out[:,-1] 即batch全取,seq_len取最后一个,d_model全取
        # 即获取了当前最后一个Token的Embedding
        # 再经由投射层映射至词表大小
        prob = model.project(out[:,-1])
        # 返回值与位置,而位置又对应词表中的词
        _, next_word = torch.max(prob,dim = 1)

        # decoder_input : (1,cur_len) token序列
        # new_word      : (1,      1) 1个token(被包装成序列)
        decoder_input = torch.cat(
            [
              decoder_input,
              torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)     
            ],
            dim = 1
        )

        if next_word == eos_idx:
            break

    # (1, seq_len) -> (seq_len) 
    # 自回归完毕得到了预测的全部序列
    return decoder_input.squeeze(0)


def run_validation(model, 
                   validation_ds,
                   tokenizer_src,
                   tokenizer_tgt,
                   max_len,
                   device,
                   print_msg,
                   global_step,
                   num_examples=2):
    model.eval()
    count = 0
    

    # 获取显示的宽度
    try:
        with os.popen('stty size','r') as console:
            _, console_width = console.read().split()
            console_width = int(console_width)
    except:
        console_width = 80

    with torch.no_grad():
        for batch in validation_ds:
            count += 1
            encoder_input = batch['encoder_input'].to(device) #(b,seq_len)
            encoder_mask  = batch['encoder_mask'].to(device) #(b,1,1,seq_len)
            # b = 1
            assert encoder_input.size(0) == 1, "验证集数据batch必须为1"

            model_out = greedy_decode(model,
                                      encoder_input,
                                      encoder_mask,
                                      tokenizer_src,
                                      tokenizer_tgt,
                                      max_len,
                                      device)
            
            # 获取文本,之后打印输出进行验证
            source_text = batch["src_text"][0]
            target_text = batch["tgt_text"][0]
            # 使用分词器将token序列解码回自然语言
            model_out_text = tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            print_msg('-'*console_width)
            print_msg(f"{f'SOURCE: ':>12}{source_text}")
            print_msg(f"{f'TARGET: ':>12}{target_text}")
            print_msg(f"{f'PREDICTED: ':>12}{model_out_text}")

            if count == num_examples:
                print_msg('-'*console_width)
                break