import torch
import torch.nn as nn

class TinyRNNoise(nn.Module):
    def __init__(self, input_dim = 40,hidden_dim = 64,num_bands = 20):
        super().__init__()
        #1、定义输入全连接层和激活函数
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.act_in = nn.Tanh()

        #2、定义循环记忆层，跨帧记忆的 GRU 层，输入 32 维，记忆也是 32 维
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True#改变输入排序，更符合逻辑，但是输出无法改变
        )

        #3、定义输出全连接层和激活函数
        self.fc_out = nn.Linear(hidden_dim,num_bands)
        self.act_out = nn.Sigmoid()

    def forward(self, x, h=None):
        # 这里的 x 就是真正输入的数据，形状: (B, T, 40)
        x = self.fc_in(x)# 变成 (B, T, 32)
        x = self.act_in(x)#激活一下，形状不变: (B, T, 32)
        out, h_next = self.gru(x,h)#输出out和新记忆

        gain = self.fc_out(out)#变成 (B, T, 20)
        gain = self.act_out(gain)#Sigmoid 压成 0~1 的频带增益: (B, T, 20)

        return gain, h_next

if __name__ == "__main__":
    model = TinyRNNoise()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params} 个 float (约 {total_params * 4 / 1024:.2f} KB)")

    dummy_x = torch.randn(2,100,40)
    gain, h_next = model(dummy_x)
    print("输入形状:", dummy_x.shape)
    print("输出增益形状:", gain.shape, "数值范围:", f"{gain.min().item():.3f} ~ {gain.max().item():.3f}")
    print("隐藏状态 h 形状:", h_next.shape)

    model.eval()
    with torch.no_grad():
        seq = torch.randn(1,10,40)
        gain_batch,_ = model(seq)
        h = None
        gains_stream = []
        for t in range(10):
            frame = seq[:, t:t+1, :]        # 取出第 t 帧，保持 (1, 1, 40) 形状
            g_t, h = model(frame, h)        # 算完这一帧，把新记忆 h 覆盖留给下一帧
            gains_stream.append(g_t)

        gain_stream = torch.cat(gains_stream, dim=1)
        diff = torch.max(torch.abs(gain_batch - gain_stream)).item()
        print(f"批量推理 vs 流式单帧推理 最大误差: {diff:.2e}")


