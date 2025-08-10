import torch
import torch.nn as nn
import math

'''
嵌入层
Token -> 对应向量嵌入
'''
class InputEmbeddings(nn.Module):
    def __init__(self, d_model : int, vocab_size : int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size,d_model)

    def forward(self,x):
        # (batch, seq_len) -> (batch, seq_len, d_model)
        # 论文中将嵌入值乘以了 self.d_model ** 0.5
        return self.embedding(x) * math.sqrt(self.d_model)
    
'''
位置编码
'''
class PositionalEncoding(nn.Module):
    def __init__(self,d_model : int,seq_len : int, dropout : float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # 位置编码矩阵
        pe = torch.zeros(seq_len, d_model)
        
        # 实际公式：pos
        # shape: (seq_len, 1)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        
        # 实现分母倒数,与原公式不同,使用e^log,实现时将真数部分的幂次前移
        # 实际公式: exp { -(2i / d_model) * log(10000) }
        # shape : (d_model / 2)
        div_term = torch.exp(-torch.arange(0,d_model,2).float() / d_model * math.log(10000))

        # 根据奇偶设置sin,cos
        pe[:, 0::2] = torch.sin(position * div_term)  
        pe[:, 1::2] = torch.cos(position * div_term)

        # (1,seq_len, d_model)
        pe = pe.unsqueeze(0)  # 增加batch维度
        # 位置编码不参与训练但作为张量参数保存
        self.register_buffer("pe", pe)

    # 位置编码与嵌入向量相加
    def forward(self, x):
        # 只将位置编码增加到输入的前 seq_len 个位置 (补充的padding位置不加)
        x = x + (self.pe[:,:x.shape[1],:]).requires_grad_(False)
        return self.dropout(x)
  
'''
层归一化
含可学习参数a和b
公式: y = a * (x-mean)/sqrt(var+eps) + b
'''
class LayerNormalization(nn.Module):
    # features 即 hidden_size(或d_model)
    def __init__(self, features : int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))

    def forward(self, x):
        # x : (batch, seq_len, hidden_size)

        # (batch, seq_len , 1)
        mean = x.mean(dim=-1, keepdim=True)
        # (batch, seq_len , 1)
        std  = x.std(dim=-1, keepdim=True)

        return self.alpha * (x - mean) / (std + self.eps) + self.bias
    

# FFN
class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout) # 训练时随机丢弃一部分神经元的输出（置零）
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x) 
        x = torch.relu(x)   
        x = self.dropout(x)  # 随机丢弃
        x = self.linear2(x)
        return x 

'''
Add & Norm 层
'''
class ResidualConnection(nn.Module):

    def __init__(self, features: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(features)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


'''
多头注意力机制
由于所有token嵌入层维度相同
因此该代码同时使用于交叉注意力
'''
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0, "d_model must be divisible by h"

        self.d_k = d_model // h  # 每个头的维度

        self.w_q = nn.Linear(d_model, d_model, bias=False) 
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)  
        self.w_o = nn.Linear(d_model, d_model, bias=False)  # 输出线性变换

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask):   
        # q, k, v: (batch, seq_len, d_model)
        q = self.w_q(q)
        k = self.w_k(k)
        v = self.w_v(v)

        # (b, seq_len, d_model) -> (b ,seq_len ,h , d_k) -> (b, h, seq_len, d_k)
        q = q.view(q.shape[0],q.shape[1],self.h,self.d_k).transpose(1,2)
        k = k.view(k.shape[0],k.shape[1],self.h,self.d_k).transpose(1,2)
        v = v.view(v.shape[0],v.shape[1],self.h,self.d_k).transpose(1,2)

        # scores : (b, h, seq_len, seq_len)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # mask: (batch, 1, seq_len, seq_len)
            scores.masked_fill_(mask == 0, -1e9)
        scores = scores.softmax(dim = -1)
        
        if self.dropout is not None:
            scores = self.dropout(scores)
        
        # x : (b, h, seq_len, d_k) 
        x = scores @ v 

        # (b, h, seq_len, d_k) -> (b, seq_len, h , d_k) -> (b, seq_len, d_model)
        x = x.transpose(1,2).contiguous().view(x.shape[0], -1, self.h * self.d_k)
        
        return self.w_o(x)

'''
Encoder中的一小层
'''
class EncoderBlock(nn.Module):
    def __init__(
        self,
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float, 
    ):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) for _ in range(2)
        ])

    # Encoder处理原语言
    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        # FFN forward 仅含x参数,无需使用lambda增加参数
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x

'''
由Encoder层堆叠而来
'''
class Encoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)  

'''
Decoder中的一小层
''' 
class DecoderBlock(nn.Module):
    def __init__(
        self, 
        features: int,
        self_attention_block: MultiHeadAttentionBlock,
        cross_attention_block: MultiHeadAttentionBlock,
        feed_forward_block: FeedForwardBlock,
        dropout: float
    ):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([
            ResidualConnection(features, dropout) for _ in range(3)
        ])
    
    def forward(self, x, encoder_output, src_mask, tgt_mask):
        # 自注意力层,含因果编码
        x = self.residual_connections[0](x,
            lambda x: self.self_attention_block(x, x, x, tgt_mask)
        )
        
        # 交叉注意力层,使用Encoder的输出
        y = encoder_output 
        x = self.residual_connections[1](x,
            lambda x: self.cross_attention_block(x, y, y, src_mask)
        )
        
        # FFN
        x = self.residual_connections[2](x, 
            self.feed_forward_block
        )
        
        return x


'''
Decoder由DecoderBlock堆叠而来
'''
class Decoder(nn.Module):
    def __init__(self, features: int, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(features)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)  # 最后进行层归一化
    
'''
紧接在Decoder之后的投影层
将Decoder的输出投影到词汇表大小
'''
class ProjectionLayer(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # (batch, seq_len, d_model) -> (batch, seq_len, vocab_size)
        return self.proj(x)
    
'''
抽象的Transformer框架,需要具体化
'''
class Transformer(nn.Module):
    def __init__(
        self,
        encoder: Encoder,
        decoder: Decoder,
        src_embed: InputEmbeddings, # 输入嵌入层
        tgt_embed: InputEmbeddings, # 输出嵌入层
        src_pos: PositionalEncoding, # 输入位置编码
        tgt_pos: PositionalEncoding, # 输出位置编码
        projection_layer: ProjectionLayer,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    # 完整的前向传播
    def forward(self, src, tgt, src_mask, tgt_mask):
        # 编码器
        src = self.src_embed(src)
        src = self.src_pos(src)
        src = self.encoder(src, src_mask)

        # 解码器
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        tgt = self.decoder(tgt, src, src_mask, tgt_mask)

        # 投影层
        return self.projection_layer(tgt)
    
    # 拆分的前向传播
    def encode(self, src, src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)
    
    def decode(self, encoder_output, src_mask, tgt, tgt_mask):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoder_output, src_mask, tgt_mask)
    
    def project(self, x):
        return self.projection_layer(x)
    


# 定义专门的函数组合模型
def build_transformer(
    src_vocab_size: int,
    tgt_vocab_size: int,
    src_seq_len: int,
    tgt_seq_len: int,
    d_model: int = 512,
    N: int = 6, # encoder,decoder小层堆叠层数
    h: int = 8, # 注意力头数
    dropout: float = 0.1,
    d_ff: int = 2048 # 前馈网络的隐藏层大小
)-> Transformer:
    # 安装原论文组装模型
    
    # 真正创建嵌入层
    src_embd = InputEmbeddings(d_model, src_vocab_size)
    tgt_embd = InputEmbeddings(d_model, tgt_vocab_size)

    # 创建位置编码
    src_pos = PositionalEncoding(d_model, src_seq_len,dropout)
    tgt_pos = PositionalEncoding(d_model, tgt_seq_len,dropout)

    # 创建encoder块(逐层堆叠)
    encoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        ffn_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(d_model,
                                     self_attention_block,
                                     ffn_block,
                                     dropout)
        encoder_blocks.append(encoder_block)

    # 创建decoder块(逐层堆叠)
    decoder_blocks = []
    for _ in range(N):
        self_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        cross_attention_block = MultiHeadAttentionBlock(d_model, h, dropout)
        ffn_block = FeedForwardBlock(d_model, d_ff, dropout)
        decoder_block = DecoderBlock(d_model,
                                     self_attention_block,
                                     cross_attention_block,
                                     ffn_block,
                                     dropout)
        decoder_blocks.append(decoder_block)

    # 创建ENCODER DECODER
    # 构建ModuleList
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    # 创建投射层
    projection_layer = ProjectionLayer(d_model, tgt_vocab_size)

    ### 组合全部信息,建立Transformer!!!!
    transformer = Transformer(
        encoder=encoder, # 编码解码部分
        decoder=decoder, 
        src_embed=src_embd, # 嵌入部分
        tgt_embed=tgt_embd,
        src_pos=src_pos, # 位置编码部分
        tgt_pos=tgt_pos,
        projection_layer=projection_layer # FFN
    )

    # 初始化参数
    for p in transformer.parameters():
        if p.dim() > 1: # 仅处理多维参数,如偏置等标量参数不做处理
            nn.init.xavier_uniform_(p)

    return transformer